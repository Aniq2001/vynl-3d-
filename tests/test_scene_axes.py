"""The empty scene is SketchUp's: white, without a grid, and only the red, green and blue axis lines through the origin,
solid the positive way and dotted the other (ui/scene_axes.py)."""
import numpy as np
import pytest
import pyvista as pv
from shapely.geometry import box

from postterra_sketchmapper.ui import scene_axes, theme
from postterra_sketchmapper.ui.guide_look import clip_matrix


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w.map_wanted = False
    yield w
    w._may_close = lambda *a: True
    w.close()


@pytest.fixture
def view():
    p = pv.Plotter(off_screen=True, window_size=(640, 420))
    p.camera_position = [(6, -14, 8), (0, 0, 0), (0, 0, 1)]
    p.camera.clipping_range = (5.0, 40.0)
    yield p
    p.close()


def _axes(win):
    return [n for n in scene_axes.NAMES if n in win.plotter.actors]


def _on_screen(P, ren):
    h = np.column_stack([P, np.ones(len(P))]) @ clip_matrix(ren).T
    return h[:, :2] / h[:, 3:], h[:, 2] / h[:, 3]


def test_the_scene_starts_white_with_the_axis_lines_only(win):
    for name in ("light", "dark"):
        vs = theme.view_style(name)
        assert (vs.bg, vs.bg_top) == ("#ffffff", "#ffffff")
    win.render_ground()
    assert not win.show_ground.isChecked() and win.show_axes_act.isChecked()
    assert _axes(win) == list(scene_axes.NAMES)
    assert "ground" not in win.plotter.actors and "grid" not in win.plotter.actors
    assert not win.plotter.renderer.axes_enabled  # nor the small axes in the corner


def test_the_grid_and_the_axes_have_their_own_switches(win):
    win.show_ground.setChecked(True)
    assert "ground" in win.plotter.actors and "grid" in win.plotter.actors and len(_axes(win)) == 3
    win.show_axes_act.setChecked(False)
    assert "grid" in win.plotter.actors and not _axes(win)
    win.show_ground.setChecked(False)
    win.show_axes_act.setChecked(True)
    assert "grid" not in win.plotter.actors and len(_axes(win)) == 3


def test_the_axes_never_count_as_part_of_the_design(win):
    win.render_ground()
    assert np.allclose(win._content_bounds(), (-30, 30, -30, 30, 0, 0), atol=0.01)  # an empty scene, as with the ground
    win.project.add_building(box(1, 1, 7, 5), 3.0)
    win._after_model_change()
    assert np.allclose(win._content_bounds(), (1, 7, 1, 5, 0, 3), atol=0.2)
    assert not any(win.plotter.actors[n].GetUseBounds() or win.plotter.actors[n].GetPickable() for n in _axes(win))


def test_the_depth_range_is_the_same_with_the_ground_hidden(win):
    """Or a building dragged a few metres towards the eye left it (and a drag jumped back)."""
    win.project.add_building(box(0, 0, 10, 6), 3.0)
    win._after_model_change()
    ren, found = win.plotter.renderer, []
    for on in (False, True, False):
        win.show_ground.setChecked(on)
        ren.ResetCameraClippingRange()
        found.append(ren.GetActiveCamera().GetClippingRange())
    assert found[0] == pytest.approx(found[1]) and found[2] == pytest.approx(found[1])
    p = pv.Plotter(off_screen=True, window_size=(200, 150))  # and there is nothing to see of it
    p.set_background("white")
    p.renderer.AddActor(win.plotter.actors[scene_axes.REACH_NAME])
    p.camera_position = [(0, 0, 200), (0, 0, 0), (0, 1, 0)]
    p.render()
    assert np.asarray(p.screenshot(return_img=True))[..., :3].min() == 255
    p.close()


def test_present_has_a_ground_and_no_axis_lines(win):
    win.render_ground()
    win.enter_present()
    assert "ground" in win.plotter.actors and not _axes(win)
    win.leave_present()
    assert "ground" not in win.plotter.actors and len(_axes(win)) == 3


def test_the_axes_follow_turned_axes_and_the_ground(win):
    win.project.add_building(box(1, 1, 7, 5), 3.0, base_z=2.0)
    win._after_model_change()
    assert np.allclose([r["origin"] for r in win._axis_rows.values()], (0, 0, 2))
    win.set_draw_axes(30.0)
    red = win._axis_rows["draw_axes_red"]
    assert np.allclose(red["direction"], (np.cos(np.radians(30)), 0.5, 0))


@pytest.mark.parametrize("parallel", (False, True))
@pytest.mark.parametrize("way", ((1, 0, 0), (0, 1, 0), (0, 0, 1)))
def test_solid_one_way_dotted_the_other_and_never_cut_off(view, way, parallel):
    ren = view.renderer
    if parallel:
        view.enable_parallel_projection()
        view.camera.parallel_scale = 8
    view.camera.clipping_range = (15.0, 18.0)  # a small design: much of each line is outside the depth range
    way = np.array(way, float)
    mesh = scene_axes.axis_mesh((0, 0, 0), way, ren)
    xy, z = _on_screen(mesh.points, ren)
    assert np.abs(z).max() <= 1.0 and np.abs(xy).max() <= 1.001  # inside the depth range and the picture
    o, w = (_on_screen(np.array([p], float), ren)[0][0] for p in ((0, 0, 0), way))
    along, off = (w - o) / np.linalg.norm(w - o), (xy - o) @ np.array([[0, -1], [1, 0]])
    assert np.abs(off @ along).max() < 1e-4  # still on the line, as the eye sees it
    t = (xy - o) @ along
    a, b = t[0::2], t[1::2]
    solid = (a + b) > 1e-6
    assert (b - a)[solid].sum() == pytest.approx(t.max(), abs=1e-3)  # one line without gaps, from the origin
    assert max(np.abs(xy[t.argmax()])) > 0.99 or not parallel  # ... to the edge (or to the horizon)
    dots = np.sort(-a[~solid])
    assert len(dots) > 20
    px = np.linalg.norm((xy[0::2] - xy[1::2])[~solid] * (320, 210), axis=1)
    assert np.median(px) == pytest.approx(scene_axes.DOT_PX, abs=0.05)


def test_the_axes_are_laid_out_again_for_another_view(win, view):
    win.render_ground()
    actor = win.plotter.actors["draw_axes_red"]
    win._axes_follow(view.renderer)
    first = np.array(actor.GetMapper().GetInput().points)
    win._axes_follow(view.renderer)
    assert np.array_equal(first, actor.GetMapper().GetInput().points)
    view.camera_position = [(-8, -9, 4), (0, 0, 0), (0, 0, 1)]
    win._axes_follow(view.renderer)
    assert not np.array_equal(first, actor.GetMapper().GetInput().points)


def test_the_axes_show_in_pixels_and_stand_behind_the_design(win):
    win.project.add_building(box(1, 1, 7, 5), 3.0)
    win._after_model_change()
    p = pv.Plotter(off_screen=True, window_size=(640, 420))
    p.set_background("white")
    for name in scene_axes.NAMES:
        p.renderer.AddActor(win.plotter.actors[name])
    for a in win.model_actors:
        p.renderer.AddActor(a)
    p.renderer.AddObserver("StartEvent", win._axes_follow)

    def coloured(pos):
        p.camera_position = [pos, (2, 0, 1), (0, 0, 1)]
        p.renderer.ResetCameraClippingRange()
        p.render()
        im = np.asarray(p.screenshot(return_img=True))[..., :3].astype(int)
        return im, (im.max(axis=2) - im.min(axis=2)) > 25

    im, front = coloured((12, -22, 12))
    r, g, b = (im[..., i] for i in range(3))
    assert (front & (r > g + 40) & (r > b + 40)).sum() > 200  # red, far past the 6 m building's depth range
    assert (front & (g > r + 20) & (g > b)).sum() > 100 and (front & (b > r + 40) & (b > g + 40)).sum() > 100
    _im, behind = coloured((20, 24, 9))  # the origin is behind the building
    h = _on_screen(np.array([[0.0, 0, 0]]), p.renderer)[0][0]
    x, y = int((h[0] + 1) * 320), int((1 - h[1]) * 210)
    assert not behind[y - 3:y + 4, x - 3:x + 4].any()
    p.close()


def test_pictures_leave_the_axes_out():
    from postterra_sketchmapper.ui import picture_part

    assert set(scene_axes.NAMES) <= set(picture_part.EDITING)


def _contrast(a, b):
    def lum(c):
        v = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in (c.redF(), c.greenF(), c.blueF())]
        return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]

    hi, lo = sorted((lum(a), lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


@pytest.mark.parametrize("name", ("dark", "graphite"))
@pytest.mark.parametrize("liquid", (True, False))
def test_text_on_dark_glass_stays_readable_over_the_white_scene(qapp, name, liquid):
    from PySide6 import QtCore, QtGui

    from postterra_sketchmapper.ui import appearance, glass

    theme.set_active(appearance.preset(name))
    try:
        pal = theme.palette("dark")
        white = QtGui.QImage(300, 200, QtGui.QImage.Format_RGB888)
        white.fill(QtGui.QColor("white"))
        out = QtGui.QImage(300, 200, QtGui.QImage.Format_ARGB32_Premultiplied)
        out.fill(QtGui.QColor("white"))
        p = QtGui.QPainter(out)
        rect = QtCore.QRectF(0, 0, 300, 200)
        if liquid:
            deep, lens, _lum = glass.liquid_pictures(white, 12, False)
            glass.paint_liquid_glass(p, rect, 12, deep, lens, pal, None, white.size())
        else:
            glass.paint_glass(p, rect, 12, white, pal)
        p.end()
        for y in (40, 100, 170):
            behind = out.pixelColor(150, y)
            assert _contrast(behind, theme.qcolor(pal["text"])) > 7.0, (y, behind.name())
            assert _contrast(behind, theme.qcolor(pal["muted"])) > 3.0, (y, behind.name())
    finally:
        theme.set_active(appearance.preset("light"))
