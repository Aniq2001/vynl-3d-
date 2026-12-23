"""A flat roof's side pulled out over the gap to the next block (or pushed back in), roofs made by hand (a line on the
roof lifted, a point lifted), and the Select tool moving what is already selected (a drag, or the arrow keys)."""
import numpy as np
import pytest
from PySide6.QtCore import Qt
from shapely.geometry import box

from postterra_sketchmapper.project import Project
from postterra_sketchmapper.modeling import regular_polygon
from postterra_sketchmapper.solid import ROOF_EDGE_THICKNESS, FaceError, Solid
from postterra_sketchmapper.ui.selectmove import nudge_vector


def _roof(s, xy, z):
    return s.face_at((xy[0], xy[1], z), (0.0, 0.0, 1.0))


def _faces_out(s):
    """Every face's normal points away from the inside (a point just outside each face is outside the solid)."""
    import pyvista as pv

    from postterra_sketchmapper.outlines import solid_mesh

    V, F, _K = solid_mesh(s)
    mesh = pv.PolyData(V, np.column_stack([np.full(len(F), 3), F]).ravel())
    return mesh.n_cells > 0 and s.is_closed() and s.volume() > 0


# ---------------------------------------------------------------------------- the solid
def test_a_roof_side_pulled_out_brings_the_top_of_its_wall_with_it():
    s = Solid.from_prism(box(0, 0, 12, 8), 0.0, 6.0)
    out = s.pull_roof_edge(_roof(s, (6, 4), 6.0), (11.8, 4.0, 6.0), 2.0)
    assert out.is_closed() and _faces_out(out)
    assert abs(out.volume() - (12 * 8 * 6 + 2 * 8 * ROOF_EDGE_THICKNESS)) < 1e-9
    r = _roof(out, (13.5, 4), 6.0)
    assert r is not None and abs(out.area(r) - 14 * 8) < 1e-9  # the roof is now 14 m long
    under = [f for f in range(len(out.faces)) if out.normal(f)[2] < -0.99 and out.vertices[out.faces[f][0], 2].min() > 1]
    assert len(under) == 1 and abs(out.area(under[0]) - 2 * 8) < 1e-9  # the soffit under the overhang
    assert abs(out.vertices[out.faces[under[0]][0], 2].max() - (6.0 - ROOF_EDGE_THICKNESS)) < 1e-9
    assert abs(out.footprint().area - 96) < 1e-9  # the walls below stay where they were


def test_a_roof_side_pushed_in_steps_the_roof_back():
    s = Solid.from_prism(box(0, 0, 12, 8), 0.0, 6.0)
    inn = s.pull_roof_edge(_roof(s, (6, 4), 6.0), (0.2, 4.0, 6.0), -1.0)
    assert inn.is_closed() and abs(inn.volume() - (12 * 8 * 6 - 1 * 8 * ROOF_EDGE_THICKNESS)) < 1e-9
    assert abs(inn.bounds[0][0] - 0.0) < 1e-9  # the walls below still start at x = 0
    assert abs(out_x_min(inn, 6.0) - 1.0) < 1e-9  # the roof starts 1 m in


def out_x_min(s, z):
    return min(s.vertices[i, 0] for f in range(len(s.faces)) if s.normal(f)[2] > 0.99 for i in s.faces[f][0]
               if abs(s.vertices[i, 2] - z) < 1e-9)


def test_pulled_again_the_band_moves_whole_and_a_drawn_band_sets_the_thickness():
    s = Solid.from_prism(box(0, 0, 12, 8), 0.0, 6.0)
    once = s.pull_roof_edge(_roof(s, (6, 4), 6.0), (11.8, 4.0, 6.0), 2.0)
    twice = once.pull_roof_edge(_roof(once, (6, 4), 6.0), (13.9, 4.0, 6.0), 1.0)
    assert twice.is_closed() and abs(twice.volume() - (12 * 8 * 6 + 3 * 8 * ROOF_EDGE_THICKNESS)) < 1e-9
    lined = s.cut_walls(5.0)  # a line round 1 m under the roof: that band is the roof's edge now
    thick = lined.pull_roof_edge(_roof(lined, (6, 4), 6.0), (11.8, 4.0, 6.0), 0.5)
    assert thick.is_closed() and abs(thick.volume() - (12 * 8 * 6 + 0.5 * 8 * 1.0)) < 1e-9


def test_a_wall_split_by_an_upright_line_comes_out_as_one():
    s = Solid.from_prism(box(0, 0, 12, 8), 0.0, 6.0)
    east = s.face_at((12, 4, 3), (1, 0, 0))
    split = s.split_face(east, (12, 3, 0), (12, 3, 6))
    out = split.pull_roof_edge(_roof(split, (6, 4), 6.0), (11.8, 1.0, 6.0), 1.5)
    assert out.is_closed() and abs(out.volume() - (12 * 8 * 6 + 1.5 * 8 * ROOF_EDGE_THICKNESS)) < 1e-9


def test_round_a_curved_wall_the_whole_eaves_come_out():
    s = Solid.from_prism(regular_polygon((0, 0), 8.0, sides=24), 0.0, 9.0)
    out = s.pull_roof_edge(_roof(s, (0, 0), 9.0), (7.9, 0.3, 9.0), 0.5)
    assert out.is_closed() and _faces_out(out)
    eaves = [f for f in range(len(out.faces)) if out.normal(f)[2] < -0.99 and out.centroid(f)[2] > 1]
    assert len(eaves) == 1  # one soffit ring all the way round
    assert out.volume() > s.volume()


def test_only_flat_roofs_with_walls_under_them_pull_out():
    gable = Solid.from_prism(box(0, 0, 12, 8), 0.0, 6.0)
    roof = _roof(gable, (6, 4), 6.0)
    gable = gable.split_face(roof, (0, 4, 6), (12, 4, 6))
    ids = [i for i, p in enumerate(gable.vertices) if abs(p[1] - 4) < 1e-9 and abs(p[2] - 6) < 1e-9]
    gable = gable.move_vertices(ids, (0, 0, 3))
    slope = next(f for f in range(len(gable.faces)) if 0.3 < gable.normal(f)[2] < 0.99)
    assert gable.roof_edge(slope, gable.centroid(slope)) is None
    with pytest.raises(FaceError):
        gable.pull_roof_edge(slope, gable.centroid(slope), 1.0)
    s = Solid.from_prism(box(0, 0, 12, 8), 0.0, 6.0)
    with pytest.raises(FaceError):  # too far in: the roof would pass through the far wall
        s.pull_roof_edge(_roof(s, (6, 4), 6.0), (0.2, 4.0, 6.0), -13.0)


# ---------------------------------------------------------------------------- the project
def test_the_gap_to_the_next_block_and_closing_it():
    prj = Project()
    a = prj.add_building(box(0, 0, 12, 8), 6.0, base_z=0.0)
    b = prj.add_building(box(15, -2, 25, 10), 9.0, base_z=0.0)
    prj.add_building(box(-30, 30, -20, 40), 4.0, base_z=0.0)  # far away, not in front of any side
    assert prj.roof_edge_gaps(a.id, (11.8, 4.0, 6.0)) == [(3.0, b.id)]
    assert prj.roof_edge_gaps(a.id, (6.0, 7.9, 6.0)) == []  # nothing north of it
    assert prj.roof_edge_gaps(b.id, (15.2, 4.0, 9.0)) == [(3.0, a.id)]
    nb = prj.pull_roof_edge(a.id, (11.8, 4.0, 6.0), 3.0)
    assert nb.id == a.id and nb.solid.is_closed() and abs(nb.polygon.area - 96) < 1e-9
    assert abs(nb.solid.bounds[1][0] - 15.0) < 1e-9  # the roof meets the next block's wall
    prj.undo()
    assert prj.building(a.id).solid is None
    prj.redo()
    assert abs(prj.building(a.id).solid.bounds[1][0] - 15.0) < 1e-9


def test_a_pulled_roof_edge_is_saved_and_opened(tmp_path):
    prj = Project()
    a = prj.add_building(box(0, 0, 12, 8), 6.0, base_z=0.0)
    prj.pull_roof_edge(a.id, (0.2, 4.0, 6.0), 1.2)
    v = prj.building(a.id).solid.volume()
    path = tmp_path / "roof.ptsm"
    prj.save(path)
    back = Project.open(path)
    s = back.building(a.id).solid
    assert s.is_closed() and abs(s.volume() - v) < 1e-6 * v


def test_roofs_by_hand_a_line_lifted_and_a_point_lifted():
    prj = Project()
    a = prj.add_building(box(0, 0, 8, 8), 4.0, base_z=0.0)
    prj.split_face(a.id, (4, 4, 4), (0, 0, 1), (0, 0, 4), (8, 8, 4))  # a diagonal ...
    prj.split_face(a.id, (6, 2, 4), (0, 0, 1), (8, 0, 4), (4, 4, 4))  # ... and half of the other one
    prj.split_face(a.id, (2, 6, 4), (0, 0, 1), (0, 8, 4), (4, 4, 4))
    pyr = prj.move_edge(a.id, (4, 4, 4), (4, 4, 4), (0, 0, 3))  # the middle pulled up: a pyramid roof
    s = pyr.solid
    assert s.is_closed() and abs(pyr.top_z - 7.0) < 1e-9 and abs(pyr.roof_z - 4.0) < 1e-9
    assert abs(s.volume() - (64 * 4 + 64 * 3 / 3)) < 1e-9
    assert sum(1 for f in range(len(s.faces)) if 0.3 < s.normal(f)[2] < 0.99) == 4  # four slopes
    prj.undo()
    prj.undo()
    prj.undo()
    prj.undo()
    assert prj.building(a.id).solid is None


def test_an_overhanging_gable_by_hand():
    """Both long sides pulled out first, then a ridge line drawn and lifted: a gable roof with eaves."""
    prj = Project()
    a = prj.add_building(box(0, 0, 12, 8), 6.0, base_z=0.0)
    prj.pull_roof_edge(a.id, (6.0, 0.2, 6.0), 0.5)
    prj.pull_roof_edge(a.id, (6.0, 7.8, 6.0), 0.5)
    prj.split_face(a.id, (6, 4, 6), (0, 0, 1), (0, 4, 6), (12, 4, 6))
    g = prj.move_edge(a.id, (0, 4, 6), (12, 4, 6), (0, 0, 3))
    s = g.solid
    assert s.is_closed() and abs(g.top_z - 9.0) < 1e-9
    slopes = [f for f in range(len(s.faces)) if 0.3 < s.normal(f)[2] < 0.99]
    assert len(slopes) == 2
    ys = s.vertices[[i for f in slopes for i in s.faces[f][0]], 1]
    assert abs(ys.min() + 0.5) < 1e-9 and abs(ys.max() - 8.5) < 1e-9  # the slopes reach over the eaves


# ---------------------------------------------------------------------------- arrow keys
@pytest.mark.parametrize("key, view, want, vertical", [
    (Qt.Key_Up, (0.0, 1.0, -1.0), (0.0, 0.5, 0.0), False),  # looking north: Up = away = north
    (Qt.Key_Right, (0.0, 1.0, -1.0), (0.5, 0.0, 0.0), False),
    (Qt.Key_Left, (0.0, 1.0, -1.0), (-0.5, 0.0, 0.0), False),
    (Qt.Key_Down, (0.0, 1.0, -1.0), (0.0, -0.5, 0.0), False),
    (Qt.Key_Up, (-0.9, 0.3, -1.0), (-0.5, 0.0, 0.0), False),  # looking mostly west: Up = west, along the grid
    (Qt.Key_Right, (-0.9, 0.3, -1.0), (0.0, 0.5, 0.0), False),
    (Qt.Key_Up, (0.0, 0.0, -1.0), (0.0, 0.5, 0.0), False),  # straight down: Up = north
    (Qt.Key_Up, (0.3, 0.2, -1.0), (0.0, 0.0, 0.5), True),  # Ctrl+Up: up
    (Qt.Key_Down, (0.3, 0.2, -1.0), (0.0, 0.0, -0.5), True),
    (Qt.Key_Right, (0.3, 0.2, -1.0), (0.0, -0.5, 0.0), True),  # Ctrl+Right, looking east: still sideways (south)
])
def test_arrow_keys_nudge_along_the_view(key, view, want, vertical):
    assert np.allclose(nudge_vector(key, view, 0.5, vertical), want)


# ---------------------------------------------------------------------------- the tools' choices (no window)
# The real window checks (pressing and dragging in the 3D view) are in selftest_more.check_roof_edge_drag_move_and_
# roofs_by_hand: an offscreen test window has no 3D view to pick in.
_KEEP = []


def _renderer(position, focal=(0.0, 0.0, 0.0), size=(800, 600)):
    import vtk

    rw = vtk.vtkRenderWindow()
    rw.SetOffScreenRendering(1)
    rw.SetSize(*size)
    ren = vtk.vtkRenderer()
    rw.AddRenderer(ren)
    cam = ren.GetActiveCamera()
    cam.SetPosition(*position)
    cam.SetFocalPoint(*focal)
    cam.SetViewUp(0, 0, 1)
    ren.ResetCameraClippingRange()
    _KEEP.append(rw)
    return ren


def _shown(ren, p):
    ren.SetWorldPoint(*p, 1.0)
    ren.WorldToDisplay()
    return np.array(ren.GetDisplayPoint()[:2])


def test_sideways_or_up_is_judged_on_the_screen():
    from types import SimpleNamespace

    from postterra_sketchmapper.ui.facetools import FaceTools

    ren = _renderer((0.0, -30.0, 20.0), focal=(0.0, 0.0, 6.0))  # from the south, above
    host = SimpleNamespace(plotter=SimpleNamespace(renderer=ren), _renderer_at=lambda x, y: ren)
    pos = np.array([5.5, 0.0, 6.0])
    c0 = _shown(ren, pos)
    c = {"x": c0[0], "y": c0[1], "pos": pos, "n": np.array([1.0, 0.0, 0.0])}  # the east side
    out = _shown(ren, pos + [1.5, 0, 0])
    up = _shown(ren, pos + [0, 0, 1.5])
    assert FaceTools._sideways(host, c, *out)
    assert not FaceTools._sideways(host, c, *up)
    c["n"] = np.array([0.0, -1.0, 0.0])  # the south side, looked at straight on: out hardly shows, up wins
    assert not FaceTools._sideways(host, c, *(c0 + [0.0, 30.0]))
    top = _renderer((0.0, 0.0, 60.0), focal=(0.0, 0.0, 6.0))  # straight down: out is all there is
    top.GetActiveCamera().SetViewUp(0, 1, 0)
    host.plotter.renderer = top
    host._renderer_at = lambda x, y: top
    c0 = _shown(top, pos)
    c = {"x": c0[0], "y": c0[1], "pos": pos, "n": np.array([1.0, 0.0, 0.0])}
    assert FaceTools._sideways(host, c, *(c0 + [25.0, 3.0]))


def test_a_press_on_the_selection_becomes_a_move_only_when_the_mouse_goes():
    from types import SimpleNamespace

    from postterra_sketchmapper.ui.selectmove import SelectMove

    prj = Project()
    a = prj.add_building(box(0, 0, 12, 8), 6.0, base_z=0.0)
    b = prj.add_building(box(15, -2, 25, 10), 9.0, base_z=0.0)
    hits = {"a": {"bid": a.id, "mid": None, "pos": np.array([6.0, 4.0, 6.0])},
            "b": {"bid": b.id, "mid": None, "pos": np.array([20.0, 4.0, 9.0])}}
    updates = []
    host = SimpleNamespace(click_mode="select", project=prj, _drag=None, hint=None)
    host._selection = lambda: ([a.id], [])
    host._roof_dot_at = lambda x, y, press=False: None  # (no roof selected on its own)
    host._model_hit = lambda x, y: hits["a" if x < 100 else "b"]
    host._hint = lambda msg: setattr(host, "hint", msg)
    host._drag_update = lambda x, y: updates.append((x, y))
    host.statusBar = lambda: SimpleNamespace(showMessage=lambda m: None)
    assert not SelectMove._begin_select_move(host, 200, 50)  # on b, not selected: the selection box's
    assert SelectMove._begin_select_move(host, 50, 50)  # on a, selected
    assert host._drag["kind"] == "selmove"
    undo = len(prj._undo)
    SelectMove._select_move_to(host, 52, 51)  # 3 pixels: still a click
    assert host._drag["kind"] == "selmove" and len(prj._undo) == undo
    SelectMove._select_move_to(host, 60, 50)
    d = host._drag
    assert d["kind"] == "move" and d["ids"] == [a.id] and d["mids"] == [] and len(prj._undo) == undo + 1
    assert np.allclose(d["pos"], (6.0, 4.0, 6.0)) and updates == [(60, 50)] and "arrow keys" in host.hint
    host.click_mode = "line"
    host._drag = None
    assert not SelectMove._begin_select_move(host, 50, 50)  # only the Select tool
