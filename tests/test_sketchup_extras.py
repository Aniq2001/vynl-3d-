"""SketchUp's ways of working added in ui/sketchup_extras.py: the typed arrays after a Ctrl copy (5x, *5, /5) and
the selection box (window: wholly inside; crossing: touching)."""
import numpy as np
import pytest
import vtk
from shapely.geometry import box

from postterra_sketchmapper.project import Project, _translation
from postterra_sketchmapper.ui.sketchup_extras import (array_steps, box_hits, loop_is_anticlockwise,
                                                       loop_takes_touched, parse_array, project_to_display)


@pytest.mark.parametrize("text, want", [
    ("5x", ("times", 5)), (" 5 X ", ("times", 5)), ("x5", ("times", 5)), ("*5", ("times", 5)), ("5*", ("times", 5)),
    ("/5", ("divide", 5)), ("/ 12", ("divide", 12)), ("12×", ("times", 12)),
])
def test_typed_arrays_read_like_sketchup(text, want):
    assert parse_array(text) == want


@pytest.mark.parametrize("text", ["5", "5m", "x", "/", "5x2", "-5x", "5/", ""])
def test_other_text_is_not_an_array(text):
    assert parse_array(text) is None


def test_times_goes_on_past_the_copy_and_divide_fills_in_between():
    assert array_steps("times", 5) == [2.0, 3.0, 4.0, 5.0]  # the copy is the 1st: 4 more, one after another
    assert array_steps("times", 1) == []
    assert array_steps("divide", 4) == [0.25, 0.5, 0.75]  # between the original (0) and the copy (1)
    assert array_steps("divide", 1) == []


def test_an_array_of_a_moved_copy_is_one_undo_step():
    prj = Project()
    a = prj.add_building(box(0, 0, 4, 4), 3.0, base_z=0.0)
    (c,), _ = prj.copy_items([a.id], [], 0.0, 0.0)
    prj.move_items([c], [], 6.0, 0.0, checkpoint=False)
    undo = len(prj._undo)
    prj._copy_with([a.id], [], [_translation(6.0 * s, 0.0) for s in array_steps("times", 4)])
    xs = sorted(round(b.polygon.bounds[0], 6) for b in prj.buildings)
    assert xs == [0.0, 6.0, 12.0, 18.0, 24.0]
    assert len(prj._undo) == undo + 1
    prj.undo()
    assert sorted(round(b.polygon.bounds[0], 6) for b in prj.buildings) == [0.0, 6.0]


_KEEP = []


def _renderer(size=(800, 600)):
    rw = vtk.vtkRenderWindow()
    rw.SetOffScreenRendering(1)
    rw.SetSize(*size)
    ren = vtk.vtkRenderer()
    rw.AddRenderer(ren)
    cam = ren.GetActiveCamera()
    cam.SetPosition(0, 0, 100)
    cam.SetFocalPoint(0, 0, 0)
    cam.SetViewUp(0, 1, 0)
    cam.SetParallelProjection(True)
    cam.SetParallelScale(30.0)  # 60 m from the bottom of the view to the top: 10 pixels a metre
    _KEEP.append(rw)  # the renderer only holds its window weakly
    return ren


def test_points_land_on_the_pixels_vtk_draws_them_at():
    ren = _renderer()
    pts = np.array([[0.0, 0.0, 0.0], [10.0, -5.0, 0.0], [-20.0, 12.0, 3.0]])
    xy, front = project_to_display(ren, pts)
    assert front.all()
    for p, got in zip(pts, xy):
        ren.SetWorldPoint(*p, 1.0)
        ren.WorldToDisplay()
        assert np.allclose(got, ren.GetDisplayPoint()[:2], atol=1e-6)
    assert np.allclose(xy[0], (400, 300)) and np.allclose(xy[1], (500, 250))


def test_a_window_needs_all_of_it_and_a_crossing_any_of_it():
    ren = _renderer()
    corners = np.array([[x, y, 0.0] for x in (0, 10) for y in (0, 10)])  # pixels 400..500 across, 300..400 up
    pts, front = project_to_display(ren, corners)
    assert box_hits(pts, front, (390, 290, 510, 410), crossing=False)
    assert not box_hits(pts, front, (450, 290, 510, 410), crossing=False)  # only half inside
    assert box_hits(pts, front, (450, 290, 510, 410), crossing=True)
    assert not box_hits(pts, front, (520, 290, 600, 410), crossing=True)  # beside it
    assert box_hits(pts, front, (420, 320, 430, 330), crossing=True)  # a small box in its middle touches it
    assert not box_hits(pts[:0], front[:0], (0, 0, 800, 600), crossing=True)


# ---------------------------------------------------------------------------------------------- Lasso
L_LOOP = [(0, 0), (10, 0), (10, 4), (4, 4), (4, 10), (0, 10)]  # an L: its foot along the bottom, a notch top right


def _square(x0, y0, x1, y1):
    return np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], float)


def test_box_hits_takes_a_loop():
    from shapely.geometry import Polygon

    loop = Polygon(L_LOOP)
    front = np.ones(4, bool)
    in_foot, in_notch, on_corner = _square(6, 1, 9, 3), _square(6, 6, 9, 9), _square(3, 3, 6, 6)
    assert box_hits(in_foot, front, loop, crossing=False)
    assert not box_hits(in_notch, front, loop, crossing=False)
    assert not box_hits(on_corner, front, loop, crossing=False)
    assert not box_hits(in_notch, front, loop, crossing=True)
    assert box_hits(on_corner, front, loop, crossing=True)


def test_a_clockwise_loop_takes_what_it_touches():
    square = [(0, 0), (10, 0), (10, 10), (0, 10)]  # display y points up: this goes round anticlockwise
    assert loop_is_anticlockwise(np.array(square, float))
    assert not loop_is_anticlockwise(np.array(square[::-1], float))
    # IngeTrazo's: anticlockwise takes what it touches, clockwise only what is wholly inside
    assert loop_takes_touched(square) and not loop_takes_touched(square[::-1]) and not loop_takes_touched(square[:2])
