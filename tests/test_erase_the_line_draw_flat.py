"""The Eraser takes the line and leaves the block; what is drawn on the ground stays flat until it is pulled up."""
import numpy as np
import pytest
from shapely.geometry import Polygon, box

from postterra_sketchmapper import face_make, line_erase, lines3d
from postterra_sketchmapper.project import Project, _solid_of
from test_erase_edges import aim, px, sweep, win  # noqa: F401


def two_blocks(prj, high=6.0, low=6.0):
    a = prj.add_building(box(0, 0, 10, 8), high)
    b = prj.add_building(box(0, -6, 10, 0), low)
    return a, b


def drawn(prj, poly, z=0.0):
    prj.checkpoint()
    got = face_make.auto_face(prj, np.array([[x, y, z] for x, y in poly.exterior.coords[:-1]]), True)
    return got["faces"]


# ---------------------------------------------------------------------------------------------- without a window
def test_the_line_between_two_flush_blocks_joins_them():
    prj = Project()
    a, b = two_blocks(prj)
    prj.checkpoint()
    n = len(prj._undo)
    assert line_erase.erase_line(prj, a.id, (0, 0, 6), (10, 0, 6), (5, 0, 6), [a.id, b.id]) == "joined"
    assert [x.id for x in prj.buildings] == [a.id] and len(prj._undo) == n + 1
    one = prj.buildings[0]
    assert one.solid is None and one.area == pytest.approx(140) and one.height == pytest.approx(6)
    assert len(one.polygon.exterior.coords) == 5  # a plain rectangle, no corner left where they met
    prj.undo()
    assert len(prj.buildings) == 2


def test_blocks_of_two_heights_join_at_the_upright_line_of_their_flat_wall():
    prj = Project()
    a, b = two_blocks(prj, 6.0, 2.95)
    assert line_erase.erase_line(prj, a.id, (0, 0, 0), (0, 0, 6), (0, 0, 1.5), [a.id, b.id]) == "joined"
    s = _solid_of(prj.buildings[0])
    assert len(prj.buildings) == 1 and s.is_closed() and s.volume() == pytest.approx(80 * 6 + 60 * 2.95)
    assert not line_erase._edges_at(s, np.array([0, 0, 1.5]), np.array([0, 0, 1.0]))


def test_any_other_line_is_hidden_and_the_blocks_stay():
    prj = Project()
    a, b = two_blocks(prj, 6.0, 2.95)
    # the low roof against the high wall: an inside corner, not one surface
    assert line_erase.erase_line(prj, b.id, (0, 0, 2.95), (10, 0, 2.95), (5, 0, 2.95), [a.id, b.id]) == "hidden"
    assert line_erase.erase_line(prj, a.id, (0, 8, 6), (10, 8, 6), (5, 8, 6), [a.id, b.id]) == "hidden"
    assert len(prj.buildings) == 2
    assert list(prj.building(a.id).solid.marks.values()) == ["hidden"]
    v = prj.building(a.id).solid.volume()
    nb = prj.push_pull_face(a.id, (5, 4, 6), (0, 0, 1), 2.0)  # the line stays away when its roof is pulled up
    assert nb.solid.volume() == pytest.approx(v + 160) and len(nb.solid.marks) == 1
    assert all(p[2] == 8.0 for p in next(iter(nb.solid.marks)))


def test_the_rim_of_a_round_block_goes_at_once():
    from shapely.geometry import Point

    prj = Project()
    b = prj.add_building(Point(0, 0).buffer(5, quad_segs=12), 4.0)
    s = _solid_of(b)
    i, j = next((i, j) for i, j in s.edges() if s.vertices[i][2] == s.vertices[j][2] == 4.0)
    p, q = s.vertices[i], s.vertices[j]
    assert line_erase.erase_line(prj, b.id, p, q, (p + q) / 2) == "hidden"
    marks = prj.building(b.id).solid.marks
    assert len(marks) == 48 and all(e[0][2] == e[1][2] == 4.0 for e in marks)


def test_an_eaves_line_of_a_roof_is_hidden_and_the_roof_stays():
    prj = Project()
    b = prj.add_building(box(0, 0, 10, 8), 4.0)
    from postterra_sketchmapper.roofs import RoofSpec

    prj.set_roof(b.id, RoofSpec(kind="gable"))
    s = prj.view_solid(b.id)
    z = s.vertices[:, 2].max()
    i, j = next((i, j) for i, j in s.edges() if s.vertices[i][2] > z - 1e-6 and s.vertices[j][2] > z - 1e-6)
    p, q = s.vertices[i], s.vertices[j]
    assert line_erase.erase_line(prj, b.id, p, q, (p + q) / 2, [b.id]) == "hidden"
    now = prj.building(b.id)
    assert now.roof is not None and now.roof.parametric and prj.view_solid(b.id).marks


def test_a_side_of_a_flat_face_opens_it_and_a_shared_side_joins():
    prj = Project()
    one, = drawn(prj, box(0, 0, 6, 4))
    two, = drawn(prj, box(6, 0, 9, 4))
    got = line_erase.erase_side(prj, one, (6, 2, 0))
    assert got["what"] == "joined" and len(prj.models) == 1
    _plane, poly = face_make.face_of(prj.models[0])
    assert poly.area == pytest.approx(36) and len(poly.exterior.coords) == 5
    got = line_erase.erase_side(prj, prj.models[0].id, (4, 0, 0))
    assert got["what"] == "open" and [lines3d.is_lines(m) for m in prj.models] == [True]
    runs = lines3d.runs_of(prj.models[0])
    assert len(runs) == 1 and lines3d.run_length(*runs[0]) == pytest.approx(4 + 9 + 4)
    prj.undo(), prj.undo()
    assert {m.id for m in prj.models} == {one, two}


def test_a_line_of_many_pieces_goes_piece_by_piece():
    prj = Project()
    m = lines3d.add_lines(prj, [(np.array([[0, 0, 0], [4, 0, 0], [4, 4, 0], [0, 4, 0.0]]), False)])
    assert line_erase.erase_piece(prj, m.id, (4, 2, 0))
    runs = [r for x in prj.models for r in lines3d.runs_of(x)]
    assert sorted(lines3d.run_length(*r) for r in runs) == [4, 4]
    assert line_erase.erase_piece(prj, prj.models[0].id, (2, 0, 0))
    assert not line_erase.erase_piece(prj, prj.models[0].id, (2, 4, 0)) and not prj.models
    prj.undo(), prj.undo(), prj.undo()
    assert [lines3d.run_length(*r) for r in lines3d.runs_of(prj.models[0])] == [12]


def test_the_side_of_a_circle_is_the_whole_circle():
    prj = Project()
    from shapely.geometry import Point

    mid, = drawn(prj, Point(0, 0).buffer(3, quad_segs=6))
    assert line_erase.erase_side(prj, mid, (3, 0, 0)) == {"what": "gone", "models": []} and not prj.models


def test_a_drawn_face_pulled_up_is_a_plain_block_with_the_own_colours():
    prj = Project()
    from postterra_sketchmapper import editable

    mid, = drawn(prj, box(0, 0, 6, 4))
    bid = editable.make_editable(prj, [mid])["ids"][mid]
    base = prj.building_pose([bid])
    for h in (2.0, 3.5):  # (the drag, then a typed height)
        b = prj.push_pull_face(bid, (3, 2, 0), (0, 0, 1), h, base=base)
        assert b.solid is None and b.name == "" and (b.base_z, b.roof_z) == (0.0, h) and b.area == pytest.approx(24)
    assert bid not in prj.building_textures


def test_faces_that_cross_are_cut_where_they_cross():
    prj = Project()
    drawn(prj, box(0, 0, 6, 6))
    drawn(prj, box(4, 4, 10, 10))
    areas = sorted(round(face_make.face_of(m)[1].area, 3) for m in prj.models)
    assert areas == [4, 32, 32]
    prj.undo()
    assert len(prj.models) == 1


# ---------------------------------------------------------------------------------------------- in the window
def test_the_videos_draw_stays_flat_pull_erase_the_line(win):  # noqa: F811
    prj = win.project
    aim(win, (-20, -25, 22), (5, 1, 0))
    assert win.new_h.value() == 0 and win.new_h.text() == "Flat"
    win.set_mode("poly")
    for p in ((0, 0), (10, 0), (10, 8), (0, 8)):
        win._poly_xy(p)
    assert win.finish_polygon()
    assert not prj.buildings and len(prj.models) == 1  # nothing pops up
    win.set_mode("rect")
    win._rect_xy((0, -6))
    win._rect_xy((10, 0))
    assert not prj.buildings and len(prj.models) == 2
    win.set_mode("pushpull")
    for mid, at, h in ((prj.models[0].id, (5, 4, 0), 6.0), (prj.models[1].id, (5, -3, 0), 6.0)):
        bid = win._fe_auto_edit(mid)
        prj.push_pull_face(bid, at, (0, 0, 1), h)
    win._after_model_change()
    assert [round(b.height, 6) for b in prj.buildings] == [6.0, 6.0] and all(b.solid is None for b in prj.buildings)
    win.set_mode("eraser")
    assert win.click_at(*px(win, (4, 0, 6)))
    assert len(prj.buildings) == 1 and prj.buildings[0].area == pytest.approx(140)
    assert "one now" in win.statusBar().currentMessage()
    k = len(prj.view_solid(prj.buildings[0].id).faces)
    assert win.click_at(*px(win, (0, -6, 3)))  # its corner: that line goes with its two walls (SketchUp, 18 Dec)
    assert len(prj.buildings) == 1 and prj.buildings[0].exploded
    assert len(prj.view_solid(prj.buildings[0].id).faces) == k - 2
    win.undo(), win.undo()
    assert len(prj.buildings) == 2


def test_push_pull_drags_a_flat_face_up(win):  # noqa: F811
    prj = win.project
    win._create_building(box(0, 0, 10, 8))
    aim(win, (-20, -25, 22), (5, 1, 0))
    win.set_mode("pushpull")
    n = len(prj._undo)
    a, b = px(win, (5, 4, 0)), px(win, (5, 4, 5))
    assert win._begin_drag(*a)
    win._drag_update(*b)
    win._end_drag()
    assert not prj.models and len(prj.buildings) == 1 and len(prj._undo) == n + 1
    one = prj.buildings[0]
    assert one.solid is None and one.height > 3 and one.base_z == 0
    win.undo()
    assert len(prj.models) == 1 and not prj.buildings


def test_a_sweep_over_blocks_takes_lines_in_one_step(win):  # noqa: F811
    prj = win.project
    b = prj.add_building(box(0, 0, 10, 6), 4.0)
    win._after_model_change()
    aim(win, (14, -18, 8), (6, 0, 2))
    win.set_mode("eraser")
    n = len(prj._undo)
    k = len(prj.view_solid(b.id).faces)
    sweep(win, px(win, (9, 0, 2)), px(win, (10, 1, 2)))
    assert prj.building(b.id) is not None and len(prj._undo) == n + 1
    assert prj.building(b.id).exploded and len(prj.view_solid(b.id).faces) == k - 2  # the edge took its two walls


def test_a_flat_face_in_the_window_loses_a_side(win):  # noqa: F811
    prj = win.project
    win._create_building(box(0, 0, 10, 8))
    aim(win, (-20, -25, 22), (5, 1, 0))
    win.set_mode("eraser")
    assert not win.click_at(*px(win, (5, 4, 0))) and len(prj.models) == 1
    assert win.click_at(*px(win, (5, 0, 0)))
    assert len(prj.models) == 1 and lines3d.is_lines(prj.models[0])
    assert win.click_at(*px(win, (5, 8, 0)))
    assert len(prj.models) == 1 and sum(lines3d.run_length(*r) for r in lines3d.runs_of(prj.models[0])) == pytest.approx(16)


def test_a_flat_face_has_an_outline_and_lies_over_a_ground_photo(win, tmp_path):  # noqa: F811
    from PIL import Image

    prj = win.project
    Image.effect_noise((64, 64), 60).convert("RGB").save(tmp_path / "ground.png")
    prj.add_photo_ground(tmp_path / "ground.png")
    win._create_building(box(0, 0, 4, 3))
    m = prj.models[-1]
    assert 0.005 < m.bounds()[0][2] < 0.01 and "style_edges" in win.plotter.actors
    win.show_outlines.setChecked(False)
    assert "style_edges" not in win.plotter.actors
    bid = win._fe_auto_edit(m.id)
    b = prj.push_pull_face(bid, (2, 1, m.bounds()[0][2]), (0, 0, 1), 3.0)
    assert b.base_z == 0 and b.height == pytest.approx(3.0)


def test_a_line_across_a_flat_face_cuts_it_and_three_sides_close_against_it(win):  # noqa: F811
    prj = win.project
    win._create_building(box(0, 0, 10, 8))
    win.set_mode("poly")
    win._poly_xy((4, 0))
    win._poly_xy((4, 8))
    areas = sorted(round(face_make.face_of(m)[1].area, 3) for m in prj.models)
    assert areas == [32, 48] and not win._draw_pts
    for p in ((10, 2), (14, 2), (14, 6), (10, 6)):
        win._poly_xy(p)
    assert sorted(round(face_make.face_of(m)[1].area, 3) for m in prj.models) == [16, 32, 48]


def test_a_height_still_gives_a_block_at_once(win):  # noqa: F811
    win.new_h.setValue(5.0)
    assert win._create_building(Polygon([(0, 0), (4, 0), (4, 4)]))
    assert [b.height for b in win.project.buildings] == [5.0]
