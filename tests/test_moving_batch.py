"""Orbiting a design of many parts stays smooth: while the camera moves, its small surfaces are drawn as a few merged
ones (one per look), and the real ones are back the moment it stops.

Measured on St Peter's (311 surfaces, 39k triangles): a frame took ~16 ms, nearly all of it VTK's own work per
surface on the processor; merged into 17 it took ~5.5 ms. Nothing is cut down: the same triangles, colours and
pictures, only fewer pieces. Huge models, cut (section) or moved surfaces and surfaces in more than one view are left
as they are."""
import numpy as np
import pyvista as pv
import pytest
from vtkmodules.vtkRenderingCore import vtkRenderer, vtkTexture

from postterra_sketchmapper.ui import batch, navigation
from postterra_sketchmapper.ui.batch import MovingBatch


def _surface(ren, x, color=(1.0, 0.0, 0.0), texture=None, cells=2):
    from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper

    mesh = pv.Plane(center=(x, 0, 0), i_resolution=cells, j_resolution=1).triangulate()

    m = vtkPolyDataMapper()
    m.SetInputData(mesh)
    m.ScalarVisibilityOff()
    a = vtkActor()
    a.SetMapper(m)
    a.GetProperty().SetColor(*color)
    if texture is not None:
        a.SetTexture(texture)
    ren.AddActor(a)
    return a


def _visible(ren):
    return [a for a in ren.GetActors() if a.GetVisibility()]


@pytest.fixture
def scene():
    ren = vtkRenderer()
    tex = vtkTexture()
    reds = [_surface(ren, i, (1, 0, 0)) for i in range(30)]
    blues = [_surface(ren, 40 + i, (0, 0, 1)) for i in range(30)]
    pictured = [_surface(ren, 80 + i, (1, 1, 1), texture=tex) for i in range(10)]
    return ren, reds + blues + pictured, reds, blues, pictured


def test_while_the_camera_moves_many_surfaces_are_drawn_as_a_few(scene):
    ren, actors, reds, blues, pictured = scene
    b = MovingBatch(ren)
    b.moving(actors)
    shown = _visible(ren)
    assert len(shown) == 2  # the plain colours together, the pictured ones together
    assert all(not a.GetVisibility() for a in actors)
    assert sum(a.GetMapper().GetInput().GetNumberOfCells() for a in shown) == \
        sum(a.GetMapper().GetInput().GetNumberOfCells() for a in actors)  # every triangle, none cut away
    assert any(a.GetTexture() is pictured[0].GetTexture() for a in shown)
    assert not any(a.GetPickable() for a in shown)
    b.stopped()
    assert _visible(ren) == actors  # the real surfaces are back, in the same order


def test_the_merged_copy_keeps_each_surfaces_colour(scene):
    ren, actors, reds, blues, pictured = scene
    b = MovingBatch(ren)
    b.moving(actors)
    plain = next(a for a in _visible(ren) if a.GetTexture() is None)
    rgb = pv.wrap(plain.GetMapper().GetInput()).cell_data[batch.COLOURS]
    per = reds[0].GetMapper().GetInput().GetNumberOfCells()
    assert np.array_equal(rgb[:per * 30], np.tile([255, 0, 0], (per * 30, 1)))
    assert np.array_equal(rgb[per * 30:], np.tile([0, 0, 255], (per * 30, 1)))
    assert plain.GetMapper().GetScalarVisibility()


def test_the_merged_copy_is_made_again_only_after_a_change(scene):
    ren, actors, reds, blues, pictured = scene
    b = MovingBatch(ren)
    b.moving(actors)
    first = _visible(ren)
    b.stopped()
    b.moving(actors)
    assert _visible(ren) == first  # nothing changed: the same copies
    b.stopped()
    reds[3].GetProperty().SetColor(0, 1, 0)  # a part painted green
    b.moving(actors)
    plain = next(a for a in _visible(ren) if a.GetTexture() is None)
    rgb = pv.wrap(plain.GetMapper().GetInput()).cell_data[batch.COLOURS]
    per = reds[0].GetMapper().GetInput().GetNumberOfCells()
    assert np.array_equal(rgb[3 * per], [0, 255, 0])
    b.stopped()
    b.forget()  # the model is drawn again: the copies go
    assert len(ren.GetActors()) == len(actors) and _visible(ren) == actors


def test_starting_again_with_nothing_changed_does_not_look_over_each_surface_again(scene, monkeypatch):
    """Each wheel run starts the merged copy afresh: with nothing changed that has to be quick (it was 19 ms on St
    Peter's, more than the frame it saves)."""
    ren, actors, *_ = scene
    b = MovingBatch(ren)
    b.moving(actors)
    first = _visible(ren)
    b.stopped()
    looked = []
    real = batch._eligible
    monkeypatch.setattr(batch, "_eligible", lambda a: looked.append(a) or real(a))
    b.moving(actors)
    assert looked == [] and _visible(ren) == first


def test_a_surface_hidden_or_reshaped_between_two_moves_is_seen(scene):
    ren, actors, reds, blues, pictured = scene
    b = MovingBatch(ren)
    b.moving(actors)
    b.stopped()
    reds[4].SetVisibility(False)  # hidden
    blues[0].GetMapper().SetInputData(pv.Plane(center=(40, 0, 0), i_resolution=7, j_resolution=1).triangulate())
    b.moving(actors)
    cells = sum(a.GetMapper().GetInput().GetNumberOfCells() for a in _visible(ren))
    assert cells == sum(a.GetMapper().GetInput().GetNumberOfCells() for a in actors if a is not reds[4])
    b.stopped()
    assert not reds[4].GetVisibility()


def test_a_few_surfaces_are_drawn_as_they_are(scene):
    ren, actors, *_ = scene
    b = MovingBatch(ren)
    few = actors[: batch.MIN_ACTORS - 1]
    for a in actors[batch.MIN_ACTORS - 1:]:
        a.SetVisibility(False)
    b.moving(few)
    assert _visible(ren) == few


def test_big_cut_moved_and_hidden_surfaces_are_left_alone(scene):
    ren, actors, reds, blues, pictured = scene
    big = _surface(ren, 200, cells=batch.SMALL_CELLS)  # more triangles than a small surface has
    moved = reds[0]
    moved.SetPosition(0, 0, 5)  # its own transform (copies that face the camera)
    cut = reds[1]
    cut.GetMapper().AddClippingPlane(__import__("vtkmodules.vtkCommonDataModel", fromlist=["vtkPlane"]).vtkPlane())
    hidden = reds[2]
    hidden.SetVisibility(False)
    b = MovingBatch(ren)
    b.moving(actors + [big])
    for a in (big, moved, cut):
        assert a.GetVisibility()
    assert not hidden.GetVisibility()
    b.stopped()
    assert not hidden.GetVisibility()  # a hidden surface stays hidden
    assert all(a.GetVisibility() for a in actors + [big] if a is not hidden)


def test_a_surface_shown_in_two_views_is_left_alone(scene):
    ren, actors, reds, *_ = scene
    other = vtkRenderer()
    other.AddActor(reds[5])  # a split view showing the same surface
    b = MovingBatch(ren)
    b.moving(actors)
    assert reds[5].GetVisibility()


# ------------------------------------------------------------------ in the window
@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    yield w
    w._may_close = lambda: True
    w.close()


class _Mouse:
    def __init__(self, x=100, y=100):
        self.xy = (x, y)

    def GetEventPosition(self):
        return self.xy

    def GetShiftKey(self):
        return 0


def _many_parts(win, n=50):
    win.model_actors = [win.plotter.add_mesh(pv.Plane(center=(2.0 * i, 0, 0)).triangulate(), color="tan",
                                             reset_camera=False, render=False) for i in range(n)]
    return list(win.model_actors)


def test_an_orbit_drag_draws_the_merged_copy_and_the_parts_are_back_when_it_ends(win):
    parts = _many_parts(win)
    win._nav_begin("orbit", _Mouse(), "middle")
    assert win.batch.shown and not any(a.GetVisibility() for a in parts)
    win._nav_end(_Mouse())
    assert not win.batch.shown and all(a.GetVisibility() for a in parts)


def _rest(win):
    """Wait until the wheel has rested."""
    from PySide6.QtTest import QTest

    QTest.qWait(navigation.WHEEL_REST_MS + 150)


def test_turning_the_wheel_draws_the_merged_copy_until_the_wheel_rests(win):
    """Zooming was ~20 ms a notch on St Peter's, all 332 parts drawn one by one."""
    parts = _many_parts(win)
    win.zoom_at(100, 100, 1.0)
    win.zoom_at(100, 100, 1.0)
    assert win.batch.shown and not any(a.GetVisibility() for a in parts)
    assert win.glass._camera_moving  # the glass follows 10 times a second meanwhile
    _rest(win)
    assert not win.batch.shown and all(a.GetVisibility() for a in parts)
    assert not win.glass._camera_moving


@pytest.mark.parametrize("event", ["MouseMoveEvent", "LeftButtonPressEvent", "RightButtonPressEvent"])
def test_the_mouse_moving_or_a_click_just_after_the_wheel_finds_the_real_parts(win, event):
    """The merged copy can't be picked: what the mouse does next (snapping, a Line tool click) sees the parts."""
    parts = _many_parts(win)
    win.set_mode("line")
    seen = []
    win.plotter.iren.interactor.AddObserver(event, lambda *_: seen.append(win.batch.shown), 30.0)  # as the first tool
    win.zoom_at(100, 100, 1.0)
    iren = win.plotter.iren.interactor
    iren.SetEventInformation(110, 105, 0, 0, "a", 0)
    getattr(iren, event)()
    assert seen == [False]  # the tools (up to priority 30: the right-click menu) saw the real parts
    if win._nav is not None:  # no tool took the press in this hidden window: it began an orbit
        win._nav_end(_Mouse())
    assert all(a.GetVisibility() for a in parts)
    win.escape_pressed()


def test_walk_and_look_drags_draw_the_merged_copy_too(win):
    _many_parts(win)
    win._walk = {"mode": "look"}
    win._camera_moving(True)
    assert win.batch.shown
    win._walk_stop()
    assert not win.batch.shown


def test_drawing_the_model_again_drops_the_merged_copy(win):
    parts = _many_parts(win)
    win._nav_begin("orbit", _Mouse(), "middle")
    n = len(win.plotter.renderer.GetActors())
    win.render_model()  # an edit while the camera moves (or just after)
    assert not win.batch.shown and len(win.plotter.renderer.GetActors()) < n
    win._nav = None


def test_the_glass_follows_the_view_less_often_during_a_camera_drag(win):
    win._nav_begin("orbit", _Mouse(), "middle")
    assert win.glass._camera_moving
    win._nav_end(_Mouse())
    assert not win.glass._camera_moving
