"""Fillet (fillet_edges.py, ui/fillet_part.py): edges of a building rounded or bevelled in 3D, the faces cut back to the
round; upright corners, eaves, inside corners, mitred corners, a run round a rounded corner; one undo step; what can't
be rounded is refused and nothing changes. The tool: click an edge, move away, click; a typed radius; 12s."""
import math

import numpy as np
import pytest
from shapely.geometry import Polygon, box

from postterra_sketchmapper import fillet_edges as fe
from postterra_sketchmapper.project import Project, _solid_of
from postterra_sketchmapper.solid import FaceError, Solid, mark_key

W, D, H = 10.0, 8.0, 6.0
BLOCK = W * D * H


def lost(r, k):
    """The area a 90° edge loses across it, rounded by *r* in *k* pieces."""
    return r * r * (1 - k / 2 * math.sin(math.pi / (2 * k)))


def block():
    return Solid.from_prism(box(0, 0, W, D), 0.0, H)


def sound(s):
    assert s.is_closed()
    assert all(s.polygon2d(f)[0].is_valid for f in range(len(s.faces)))
    return s


# ---------------------------------------------------------------------------------------------- the geometry
@pytest.mark.parametrize("k", [1, 2, 6, 12])
def test_upright_corner(k):
    out = sound(fe.fillet_solid(block(), [((W, 0, 0), (W, 0, H))], 1.0, k))
    assert out.volume() == pytest.approx(BLOCK - H * lost(1.0, k))
    assert len(out.faces) == 6 + k
    assert out.bounds[0] == pytest.approx([0, 0, 0]) and out.bounds[1] == pytest.approx([W, D, H])
    assert fe.find_edge(out, (W, 0, 0), (W, 0, H)) is None  # the sharp corner is gone


def test_either_way_round_and_the_floor_gets_the_arc():
    a = fe.fillet_solid(block(), [((W, 0, 0), (W, 0, H))], 1.5, 6)
    b = fe.fillet_solid(block(), [((W, 0, H), (W, 0, 0))], 1.5, 6)
    assert a.volume() == pytest.approx(b.volume())
    floor = a.face_at((5, 4, 0), (0, 0, -1))
    assert len(a.faces[floor][0]) == 4 - 1 + 7  # the corner became the round's 7 points
    assert a.footprint().area == pytest.approx(W * D - lost(1.5, 6))


def test_eaves_edge_and_a_chamfer():
    out = sound(fe.fillet_solid(block(), [((0, 0, H), (W, 0, H))], 0.8, 6))
    assert out.volume() == pytest.approx(BLOCK - W * lost(0.8, 6))
    flat = sound(fe.fillet_solid(block(), [((0, 0, H), (W, 0, H))], 0.8, 1))
    assert flat.volume() == pytest.approx(BLOCK - W * 0.32)
    assert out.vertices[:, 2].max() == pytest.approx(H) and out.footprint().area == pytest.approx(W * D)


def test_two_eaves_meet_in_a_mitre():
    edges = [((0, 0, H), (W, 0, H)), ((W, 0, H), (W, D, H))]
    flat = sound(fe.fillet_solid(block(), edges, 1.0, 1))
    assert flat.volume() == pytest.approx(BLOCK - (0.5 * W + 0.5 * D - 1 / 3))  # two cuts, their overlap once
    round_ = sound(fe.fillet_solid(block(), edges, 1.0, 6))
    assert BLOCK - (W + D) * lost(1, 6) < round_.volume() < BLOCK - (W + D - 2) * lost(1, 6)


def test_all_four_eaves_and_an_eave_with_its_corner():
    ring = [((0, 0, H), (W, 0, H)), ((W, 0, H), (W, D, H)), ((W, D, H), (0, D, H)), ((0, D, H), (0, 0, H))]
    out = sound(fe.fillet_solid(block(), ring, 1.0, 6))
    assert out.volume() < BLOCK - 2 * (W + D - 2) * lost(1, 6)
    both = sound(fe.fillet_solid(block(), [((0, 0, H), (W, 0, H)), ((W, 0, 0), (W, 0, H))], 1.0, 1))
    assert both.volume() == pytest.approx(BLOCK - (0.5 * W + 0.5 * H - 1 / 3))


def test_inside_corner_gains_and_an_eave_into_it():
    L = Solid.from_prism(Polygon([(0, 0), (10, 0), (10, 4), (4, 4), (4, 10), (0, 10)]), 0.0, H)
    out = sound(fe.fillet_solid(L, [((4, 4, 0), (4, 4, H))], 1.0, 6))
    assert out.volume() == pytest.approx(L.volume() + H * lost(1, 6))
    eave = sound(fe.fillet_solid(L, [((10, 4, H), (4, 4, H))], 1.0, 6))
    assert eave.volume() == pytest.approx(L.volume() - 6 * lost(1, 6))


def test_a_wall_split_by_a_line_is_rounded_whole():
    s = block()
    s = s.split_face(s.face_at((5, 0, 3), (0, -1, 0)), (0, 0, 3), (W, 0, 3))
    out = sound(fe.fillet_solid(s, [((W, 0, 3), (W, 0, H))], 1.0, 6))  # only the upper piece was clicked
    assert out.volume() == pytest.approx(BLOCK - H * lost(1, 6))


def test_the_eave_runs_on_round_a_rounded_corner():
    s = fe.fillet_solid(block(), [((x, y, 0), (x, y, H)) for x, y in [(0, 0), (W, 0), (W, D), (0, D)]], 1.0, 6)
    assert s.volume() == pytest.approx(BLOCK - 4 * H * lost(1, 6))
    out = sound(fe.fillet_solid(s, [((1, 0, H), (W - 1, 0, H))], 0.5, 6))
    rim = 2 * (W + D - 4) + 2 * math.pi * (1 - 0.5 * 0.3)  # roughly where the lost section sits
    assert s.volume() - out.volume() == pytest.approx(lost(0.5, 6) * rim, rel=0.03)
    assert out.vertices[:, 2].max() == pytest.approx(H)
    top = out.vertices[np.isclose(out.vertices[:, 2], H)]
    assert top[:, 1].min() == pytest.approx(0.5) and top[:, 0].max() == pytest.approx(W - 0.5)  # all the way round


def test_seams_are_soft_and_old_marks_kept():
    s = block()
    s = s.marked((0, 0, 0), (0, 0, H), "hard")
    out = fe.fillet_solid(s, [((W, 0, 0), (W, 0, H))], 1.0, 4)
    assert out.marks[mark_key((0, 0, 0), (0, 0, H))] == "hard"
    soft = [k for k, v in out.marks.items() if v == "soft"]
    assert len(soft) == 5  # the 3 seams and the 2 lines where the round meets the walls
    assert fe.fillet_solid(block(), [((W, 0, 0), (W, 0, H))], 1.0, 1).marks is None


@pytest.mark.parametrize("edges, r, says", [
    ([((W, 0, 0), (W, 0, H))], 9.0, "too big"),
    ([((0, 0, H), (W, 0, H))], 7.0, "too big"),
    ([((W, 0, 0), (W, 0, H))], 0.0, "bigger than 0"),
    ([((1, 1, 1), (2, 2, 2))], 1.0, "isn't an edge"),
    ([((0, 0, H), (W, 0, H)), ((W, 0, H), (W, D, H)), ((W, 0, 0), (W, 0, H))], 1.0, "Three or more"),
])
def test_what_cant_be_rounded_says_why(edges, r, says):
    with pytest.raises(FaceError, match=says):
        fe.fillet_solid(block(), edges, r, 6)


def test_a_line_on_a_flat_face_and_too_many_pieces():
    s = block()
    s = s.split_face(s.face_at((5, 0, 3), (0, -1, 0)), (0, 0, 3), (W, 0, 3))
    with pytest.raises(FaceError, match="flat"):
        fe.fillet_solid(s, [((0, 0, 3), (W, 0, 3))], 1.0, 6)
    with pytest.raises(FaceError, match="pieces"):
        fe.fillet_solid(block(), [((W, 0, 0), (W, 0, H))], 1.0, 65)
    assert fe.preview_lines(block(), [((W, 0, 0), (W, 0, H))], 1.0, 65) == []


def test_preview_lines_and_typed_helpers():
    lines = fe.preview_lines(block(), [((W, 0, 0), (W, 0, H))], 1.0, 3)
    assert len(lines) == 2 + 4  # the section at both ends, a line along each of its 4 points
    assert np.allclose(lines[0][:, 2], 0.0) and np.allclose(lines[1][:, 2], H)
    assert np.allclose(lines[0][0], (W - 1, 0, 0)) and np.allclose(lines[0][-1], (W, 1, 0))
    assert fe.parse_segments("12s") == 12 and fe.parse_segments(" 1 S ") == 1
    assert fe.parse_segments("12") is None and fe.parse_segments("s") is None
    r = fe.radius_at((0, 0, 0), (0, 0, 5), (3, -10, 2), (0, 1, 0))  # a ray passing 3 m from the edge's line
    assert r == pytest.approx(3.0)
    assert fe.radius_at((0, 0, 0), (0, 0, 5), (0, 0, 9), (0, 0, -1)) is None


# ---------------------------------------------------------------------------------------------- on a building
def test_a_plain_block_is_rounded_in_one_undo_step():
    prj = Project()
    b = prj.add_building(box(0, 0, W, D), H)
    assert b.solid is None
    steps = len(prj._undo)
    nb = fe.fillet_building(prj, b.id, [((W, 0, b.base_z), (W, 0, b.base_z + H))], 1.0)
    assert len(prj._undo) == steps + 1 and nb.solid is not None
    assert sound(nb.solid).volume() == pytest.approx(BLOCK - H * lost(1.0, fe.SEGMENTS))
    assert nb.polygon.area == pytest.approx(W * D - lost(1.0, fe.SEGMENTS))
    prj.undo()
    assert prj.building(b.id).solid is None and prj.building(b.id).polygon.area == pytest.approx(W * D)


def test_two_buildings_one_step_and_refused_changes_nothing():
    prj = Project()
    a = prj.add_building(box(0, 0, W, D), H)
    c = prj.add_building(box(20, 0, 24, 4), 3.0)
    steps = len(prj._undo)
    fe.fillet_buildings(prj, {a.id: [((0, 0, 0), (0, 0, H))], c.id: [((24, 4, 0), (24, 4, 3))]}, 0.5, 1)
    assert len(prj._undo) == steps + 1
    assert _solid_of(prj.building(c.id)).volume() == pytest.approx(48 - 3 * 0.125)
    before = prj.building(a.id)
    with pytest.raises(ValueError, match="too big"):
        fe.fillet_building(prj, a.id, [((W, 0, 0), (W, 0, H))], 20.0)
    assert prj.building(a.id) is before and len(prj._undo) == steps + 1
    prj.locked_items = lambda: ({a.id}, set())
    with pytest.raises(ValueError, match="locked"):
        fe.fillet_building(prj, a.id, [((W, 0, 0), (W, 0, H))], 1.0)
    assert len(prj._undo) == steps + 1


# ---------------------------------------------------------------------------------------------- the tool
@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui
    from postterra_sketchmapper.ui.fillet_part import FilletPart

    w = gui.MainWindow()  # (ui/more_tools.py gives it the Fillet)
    w.synchronous = True
    w._may_close = lambda *a: True
    w._fl_specs, w._fl_runs = ([s for s in w._more_specs if s[0] in ('filletedges',)], {n: r for word, (n, r) in w._more_runners.items() if word == n and n in ('filletedges',)})
    yield w
    w._may_close = lambda *a: True
    w.close()


def aim(win, position, focal, size=(800, 600)):
    win.plotter.interactor.resize(*size)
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


@pytest.fixture
def house(win):
    win.new_h.setValue(6.0)
    b = win.project.add_building(box(0, 0, W, D), H)
    win._after_model_change(select=[])
    aim(win, (18, -24, 16), (5, 4, 3))
    win._snap_step = lambda: 0.0
    win._tool_chosen("fillet")
    assert win.click_mode == "fillet"
    return b


def volume(win, bid):
    return sound(_solid_of(win.project.building(bid))).volume()


def test_tool_click_move_click(win, house):
    prj = win.project
    steps = len(prj._undo)
    at = px(win, (W, 0, 3))
    assert win._fl_edge_at(*at)[0] == house.id
    win._su_draw_move(*at)
    assert "fillet_over" in win.plotter.actors
    assert win._cad_click(*at) and win._fl_pick is not None and win._tool_busy()
    away = px(win, (W + 0.9, -0.9, 3))
    win._su_draw_move(*away)
    r = win._fl_pick["radius"]
    assert 0.3 < r < 2.0 and "fillet_preview" in win.plotter.actors and not win._fl_pick["error"]
    assert win._cad_click(*away)
    assert win._fl_pick is None and len(prj._undo) == steps + 1
    assert volume(win, house.id) == pytest.approx(BLOCK - H * lost(r, fe.SEGMENTS))
    assert "fillet_preview" not in win.plotter.actors
    win.undo()
    assert prj.building(house.id).solid is None


def event(win, name, p):
    iren = win.plotter.iren.interactor
    iren.SetEventInformation(int(round(p[0])), int(round(p[1])), 0, 0)
    {"LeftButtonPressEvent": win._on_left_press, "MouseMoveEvent": win._on_mouse_move,
     "LeftButtonReleaseEvent": win._on_left_release}[name](iren, name)


def test_tool_by_the_mouse_itself(win, house):
    from PySide6 import QtWidgets

    prj = win.project
    steps = len(prj._undo)
    at, away = px(win, (W, D / 2, H)), px(win, (W - 1.0, D / 2, H + 1.0))  # the right eaves
    for p in (at, away):
        event(win, "MouseMoveEvent", p)
        event(win, "LeftButtonPressEvent", p)
        event(win, "LeftButtonReleaseEvent", p)
        QtWidgets.QApplication.processEvents()
        if p is at:
            assert win._fl_pick is not None
            event(win, "MouseMoveEvent", away)
            r = win._fl_pick["radius"]
            assert r is not None and r > 0.2
    assert len(prj._undo) == steps + 1 and win._fl_pick is None
    assert volume(win, house.id) == pytest.approx(BLOCK - D * lost(r, fe.SEGMENTS))


def test_tool_typed_radius_pieces_and_esc(win, house):
    prj = win.project
    at = px(win, (W, 0, 3))
    assert win._cad_click(*at)
    win.escape_pressed()  # Esc lets the edge go, the tool stays
    assert win._fl_pick is None and win.click_mode == "fillet"
    assert win._su_draw_typed("1s")  # a flat chamfer
    assert win._cad_click(*at)
    assert win._su_draw_typed("1.5")
    assert volume(win, house.id) == pytest.approx(BLOCK - H * 1.5 ** 2 / 2)
    steps = len(prj._undo)
    assert win._su_draw_typed("8s") and win._su_draw_typed("0.5")  # a radius first: the next edge clicked takes it
    assert len(prj._undo) == steps
    assert win._cad_click(*px(win, (0, 0, 3)))  # the front left corner
    assert len(prj._undo) == steps + 1
    assert volume(win, house.id) == pytest.approx(BLOCK - H * 1.5 ** 2 / 2 - H * lost(0.5, 8))
    assert not win._su_draw_typed("zoom")  # not a radius: a command goes through
    assert win._ext_finish() and win.click_mode == "select"


def test_tool_too_big_says_why_and_changes_nothing(win, house):
    prj = win.project
    steps = len(prj._undo)
    assert win._cad_click(*px(win, (W, 0, 3)))
    assert win._su_draw_typed("9")
    assert len(prj._undo) == steps and prj.building(house.id).solid is None
    assert win._fl_pick is not None  # still picked: type a smaller one
    assert win._su_draw_typed("2") and len(prj._undo) == steps + 1


def test_tool_rounds_the_chosen_edges(win, house):
    prj = win.project
    part = ("b", house.id, "walls")
    s = win._fs_solid(part)
    chosen = {(part, fe.find_edge(s, (x, y, 0), (x, y, H))) for x, y in [(0, 0), (W, 0)]}
    win._fs_edges = {(p, (min(e), max(e))) for p, e in chosen}
    win._tool_chosen("fillet")
    assert sum(len(v) for v in win._fl_chosen().values()) == 2
    assert win._su_draw_typed("1")
    assert volume(win, house.id) == pytest.approx(BLOCK - 2 * H * lost(1, fe.SEGMENTS))
    assert len(win._fs_edges) == 0  # the chosen edges are gone with the round


def test_command_starts_the_tool(win, house):
    win.set_mode("select")
    assert [s[0] for s in win._fl_specs] == ["filletedges"]
    assert win._fl_runs["filletedges"]("") and win.click_mode == "fillet"
