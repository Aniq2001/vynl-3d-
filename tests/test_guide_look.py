"""The Tape Measure looks like SketchUp's (ui/guide_look.py): thin dashed guides whose dashes keep their size on the
screen, a thin measuring line with an arrow that takes the colour of the axis it runs along, a small length beside it,
and a picked guide in the selection colour."""
from __future__ import annotations

import numpy as np
import pytest
import pyvista as pv
from shapely.geometry import box

SOUTH = np.array([0.0, -1.0, 0.0], float)
RED, GREEN, BLUE, BLACK = "#ef4444", "#22c55e", "#2563eb", "#111827"
_KEEP = []


def _renderer(position, focal=(0.0, 0.0, 0.0), size=(800, 600), parallel=False):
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
    if parallel:
        cam.ParallelProjectionOn()
        cam.SetParallelScale(10.0)
    _KEEP.append(rw)
    return ren


def _pixels(ren, pts):
    """Where world points are drawn, in pixels, worked out apart from the code under test."""
    out = []
    for p in np.asarray(pts, float):
        ren.SetWorldPoint(*p, 1.0)
        ren.WorldToDisplay()
        out.append(ren.GetDisplayPoint()[:2])
    return np.array(out)


def _segments(actor):
    mesh = actor.GetMapper().GetInput()
    ends = np.asarray(pv.wrap(mesh).lines).reshape(-1, 3)[:, 1:]
    pts = np.asarray(pv.wrap(mesh).points, float)
    return pts[ends[:, 0]], pts[ends[:, 1]]


def _rgb(actor):
    return tuple(float(c) for c in actor.GetProperty().GetColor())


def _is(actor, colour):
    return _rgb(actor) == pytest.approx(tuple(pv.Color(colour).float_rgb), abs=1e-3)


# ------------------------------------------------------------------ the dashes (no window)
@pytest.mark.parametrize("parallel", [False, True])
def test_dashes_are_the_same_size_on_the_screen_near_and_far(parallel):
    from postterra_sketchmapper.ui import guide_look as gl

    ren = _renderer((3.0, -12.0, 5.0), (0.0, 20.0, 0.0), parallel=parallel)
    # runs away from the eye: 1 m of it is far longer on the screen near the eye than at its far end
    a, b = gl.screen_dashes([(-2.0, -5.0, 0.0)], [(2.0, 200.0, 0.0)], gl.clip_matrix(ren), ren.GetSize())
    assert len(a) > 10
    sa, sb = _pixels(ren, a), _pixels(ren, b)
    long = np.linalg.norm(sb - sa, axis=1)
    step = np.linalg.norm(np.diff(sa, axis=0), axis=1)
    assert long[:-1] == pytest.approx(gl.DASH_PX, abs=0.05)  # the last one may be cut by the line's end
    assert step == pytest.approx(gl.DASH_PX + gl.GAP_PX, abs=0.05)
    if not parallel:
        metres = np.linalg.norm(b - a, axis=1)
        assert metres[-2] > 5 * metres[0]


def test_a_guide_that_passes_behind_the_eye_is_only_drawn_in_the_view():
    from postterra_sketchmapper.ui import guide_look as gl

    ren = _renderer((0.0, -10.0, 2.0), (0.0, 10.0, 0.0))
    a, b = gl.screen_dashes([(1.0, -500.0, 0.0)], [(1.0, 500.0, 0.0)], gl.clip_matrix(ren), ren.GetSize())
    assert 0 < len(a) < 200 and np.all(np.isfinite(a)) and np.all(np.isfinite(b))
    px = np.vstack([_pixels(ren, a), _pixels(ren, b)])
    assert px[:, 0].min() > -1 and px[:, 0].max() < 801 and px[:, 1].min() > -1 and px[:, 1].max() < 601


def test_guides_out_of_the_view_have_no_dashes():
    from postterra_sketchmapper.ui import guide_look as gl

    ren = _renderer((0.0, -10.0, 2.0), (0.0, 10.0, 0.0))
    m = gl.clip_matrix(ren)
    for p, q in (((0, -50, 0), (0, -20, 0)), ((500, 0, 0), (500, 10, 0))):  # behind the eye; far to the right
        a, _b = gl.screen_dashes([p], [q], m, ren.GetSize())
        assert len(a) == 0
    assert len(gl.screen_dashes(np.zeros((0, 3)), np.zeros((0, 3)), m, ren.GetSize())[0]) == 0


# ------------------------------------------------------------------ in the window
def _look_from(win, eye, at=(5.0, 1.0, 2.0)):
    cam = win.plotter.renderer.GetActiveCamera()
    cam.SetPosition(*eye)
    cam.SetFocalPoint(*at)
    cam.SetViewUp(0, 0, 1)
    win.plotter.renderer.ResetCameraClippingRange()


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w.plotter.ren_win.SetSize(800, 600)  # (a window that was never shown has no size, so nothing to dash)
    _look_from(w, (5.0, -25.0, 10.0))
    yield w
    w._may_close = lambda: True
    w.close()


@pytest.fixture
def wall(win):
    """A 12 x 7.2 x 6 m building, its south wall under the mouse: (x, y) px -> (x / 100, 0, y / 100) m."""
    b = win.project.add_building(box(0, 0, 12, 7.2), 6.0)
    win.render_model()
    _look_from(win, (5.0, -25.0, 10.0))

    def at(x, y):
        return np.array([x / 100.0, 0.0, y / 100.0], float)

    win._model_hit = lambda x, y: {"bid": b.id, "mid": None, "pos": at(x, y), "normal": SOUTH.copy()}
    win._tape_point = at
    win._pick_tolerance = lambda screen, pixels=10: 0.35
    win.snap.setCurrentIndex(max(0, win.snap.findData(0.0)))
    win.set_mode("tape")
    return win


def _label(win) -> str:
    data = win._preview_kept[2].GetMapper().GetInputConnection(0, 0).GetProducer().GetInputDataObject(0, 0)
    return str(data.GetPointData().GetAbstractArray("labels").GetValue(0))


def test_dragging_a_guide_shows_a_thin_dashed_guide_and_a_coloured_measuring_line(wall):
    win = wall
    assert win.click_at(0, 250)  # the wall's left upright edge
    win._update_preview(96, 250)
    guide, ruler = win.plotter.actors["preview_guide"], win.plotter.actors["preview"]
    ratio = win.plotter.interactor.devicePixelRatioF()
    assert _is(guide, BLACK) and guide.GetProperty().GetLineWidth() <= 1.5 * ratio
    assert _is(ruler, RED) and ruler.GetProperty().GetLineWidth() <= 1.5 * ratio  # it runs along the red axis
    assert _label(win) == "0.96 m"
    # the dashes lie on the guide: upright at x = 0.96
    a, b = _segments(guide)
    assert len(a) > 2 and a[:, 0] == pytest.approx(0.96, abs=1e-5) and b[:, 0] == pytest.approx(0.96, abs=1e-5)
    # the measuring line goes from the edge to the guide, and ends in an arrow there
    pts = np.asarray(pv.wrap(ruler.GetMapper().GetInput()).points, float)
    assert pts[0] == pytest.approx((0.0, 0.0, 2.5), abs=0.01) and pts[1] == pytest.approx((0.96, 0.0, 2.5), abs=0.01)
    assert len(pts) == 5


def test_the_measuring_line_switches_colour_with_its_direction(wall):
    win = wall
    assert win.click_at(400, 0)  # the wall's foot
    win._update_preview(400, 150)  # up the wall
    assert _is(win.plotter.actors["preview"], BLUE) and _label(win) == "1.50 m"
    win._model_hit = lambda x, y: None
    win._tape_point = lambda x, y: np.array([4.0, -2.0, 0.0])  # out across the ground
    win._ground_point = lambda x, y: np.array([4.0, -2.0, 0.0])
    win._guide_rise = lambda g, x, y: None
    win._update_preview(400, 150)
    assert _is(win.plotter.actors["preview"], GREEN) and _label(win) == "2.00 m"
    win._cancel_drawing()
    win._guide = {"kind": "point", "start": np.zeros(3)}
    win._tape_start = np.zeros(3)
    win._tape_point = lambda x, y: np.array([2.0, 3.0, 1.0])  # along no axis
    win._update_preview(10, 10)
    assert _is(win.plotter.actors["preview"], BLACK)
    assert "preview_guide" not in win.plotter.actors


def test_stopping_or_placing_takes_the_dragged_guide_away(wall):
    win = wall
    assert win.click_at(0, 250)
    win._update_preview(96, 250)
    win._cancel_drawing()
    assert "preview_guide" not in win.plotter.actors and "preview" not in win.plotter.actors
    assert win.click_at(0, 250)
    win._update_preview(96, 250)
    assert win.click_at(96, 250)
    assert len(win.guides) == 1
    assert "preview_guide" not in win.plotter.actors and "guides" in win.plotter.actors


def test_other_tools_keep_their_own_preview_after_the_tape(wall):
    win = wall
    assert win.click_at(0, 250)
    win._update_preview(96, 250)
    line = [np.array([[0.0, 0, 0], [1, 0, 0]])]
    win._show_preview(line, [(0.5, 0, 0)], ["1.00 m"])
    assert win.plotter.actors["preview"].GetProperty().GetLineWidth() == 3


@pytest.mark.parametrize("upright", [False, True])
def test_placed_guides_are_thin_dashes_that_keep_their_size_when_the_view_moves(win, upright):
    from postterra_sketchmapper.ui import guide_look as gl

    if upright:
        win.project.add_guide_3d(np.array([2.0, 0.0, 1.0]), np.array([0.0, 0.0, 1.0]))
    win.project.add_guide((0.0, 1.0), (1.0, 0.0), 0.0)
    win.render_guides()
    actor = win.plotter.actors["guides"]
    ratio = win.plotter.interactor.devicePixelRatioF()
    assert _is(actor, BLACK) and actor.GetProperty().GetLineWidth() <= 1.5 * ratio
    bounds = actor.GetBounds()
    ren = win.plotter.renderer
    for eye in ((4.0, -12.0, 8.0), (4.0, -60.0, 30.0)):
        _look_from(win, eye)
        ren.InvokeEvent("StartEvent")  # a frame starts
        assert win.plotter.actors["guides"] is actor
        a, b = _segments(actor)
        long = np.linalg.norm(_pixels(ren, b) - _pixels(ren, a), axis=1)
        assert np.median(long) == pytest.approx(gl.DASH_PX * ratio, abs=0.05)
        assert actor.GetBounds() == pytest.approx(bounds, abs=1e-3)  # so the view's depth range stays right


def test_a_still_view_draws_nothing_again(win):
    win.project.add_guide((0.0, 1.0), (1.0, 0.0), 0.0)
    win.render_guides()
    ren, mesh = win.plotter.renderer, win.plotter.actors["guides"].GetMapper().GetInput()
    ren.InvokeEvent("StartEvent")
    made = mesh.GetMTime()
    ren.InvokeEvent("StartEvent")
    assert mesh.GetMTime() == made


def test_a_picked_guide_turns_bright_blue_dash_for_dash(win):
    win.set_theme("light")
    win.project.add_guide((0.0, 1.0), (1.0, 0.0), 2.0)
    win.project.add_guide((0.0, 4.0), (1.0, 0.0), 0.0)
    win.render_guides()
    ren = win.plotter.renderer
    ren.InvokeEvent("StartEvent")
    before = {tuple(np.round(p, 4)) for p in _segments(win.plotter.actors["guides"])[0]}
    win.select_label("guide", 0)
    ren.InvokeEvent("StartEvent")
    picked, drawn = win.plotter.actors["label_selection"], win.plotter.actors["guides"]
    assert _is(picked, "#0a5cff")
    assert picked.GetProperty().GetLineWidth() > drawn.GetProperty().GetLineWidth()
    mine, others = ({tuple(np.round(p, 4)) for p in _segments(a)[0]} for a in (picked, drawn))
    assert len(mine) > 2 and mine <= before  # the same dashes, in the same places ...
    assert not mine & others  # ... and no black ones under them


def test_a_finished_measurement_is_thin_too(win):
    win._add_measurement(np.zeros(3), np.array([3.0, 0.0, 0.0]))
    assert win.plotter.actors["measure_0"].GetProperty().GetLineWidth() <= 1.5


def test_measuring_only_shows_a_thin_line_with_an_arrow(win):
    win.set_mode("tape")
    assert win._tape_at(np.zeros(3))
    win._tape_point = lambda x, y: np.array([0.0, 5.0, 0.0])
    win._update_preview(10, 10)
    ruler = win.plotter.actors["preview"]
    assert _is(ruler, GREEN) and ruler.GetProperty().GetLineWidth() <= 1.5 * win.plotter.interactor.devicePixelRatioF()
    assert len(np.asarray(pv.wrap(ruler.GetMapper().GetInput()).points)) == 5


def test_each_view_gets_dashes_for_where_it_looks_from(win):
    from postterra_sketchmapper.ui import guide_look as gl

    win.set_view_count(3)
    win.project.add_guide((0.0, 1.0), (1.0, 0.0), 0.0)
    win.render_guides()
    actor, ratio = win.plotter.actors["guides"], win.plotter.interactor.devicePixelRatioF()
    other = next(v.renderer for v in win.order if v is not win.main_view and not win._is_plan(v))
    cam = other.GetActiveCamera()
    cam.SetPosition(5.0, -80.0, 5.0)
    cam.SetFocalPoint(5.0, 1.0, 0.0)
    cam.SetViewUp(0, 0, 1)
    for ren in (win.plotter.renderer, other):
        ren.InvokeEvent("StartEvent")
        a, b = _segments(actor)
        long = np.linalg.norm(_pixels(ren, b) - _pixels(ren, a), axis=1)
        assert np.median(long) == pytest.approx(gl.DASH_PX * ratio, abs=0.05)


def test_guides_stay_visible_when_the_theme_turns_dark(win):
    from postterra_sketchmapper.ui import guide_look as gl

    win.set_theme("light")
    win.project.add_guide((0.0, 1.0), (1.0, 0.0), 0.0)
    win.render_guides()
    assert _is(win.plotter.actors["guides"], BLACK)
    win.set_theme("dark")  # dark panels, a white scene
    assert _is(win.plotter.actors["guides"], BLACK)
    win.set_theme("contrast")
    assert _is(win.plotter.actors["guides"], gl.GUIDE_DARK_INK)
    win.set_theme("light")
    assert _is(win.plotter.actors["guides"], BLACK)


# ------------------------------------------------------------------ View > Guide thickness
def _size_menu(win) -> dict:
    menu = next(a.menu() for a in win._menu_named("View").actions() if a.menu() and a.text() == "Guide thickness")
    return {a.text(): a for a in menu.actions()}


def _dash_pixels(win, name="guides") -> float:
    a, b = _segments(win.plotter.actors[name])
    ren = win.plotter.renderer
    return float(np.median(np.linalg.norm(_pixels(ren, b) - _pixels(ren, a), axis=1)))


def test_guide_thickness_makes_guides_and_their_dashes_bigger(win):
    win.project.add_guide((0.0, 1.0), (1.0, 0.0), 0.0)
    win.render_guides()
    ratio = win.plotter.interactor.devicePixelRatioF()
    acts = _size_menu(win)
    assert list(acts) == ["Thin", "Medium", "Thick"]
    assert acts["Thin"].isChecked()  # as SketchUp's, until it is changed
    wide, dash = [], []
    for name in acts:
        acts[name].trigger()
        assert [n for n, a in acts.items() if a.isChecked()] == [name]
        wide.append(win.plotter.actors["guides"].GetProperty().GetLineWidth() / ratio)
        dash.append(_dash_pixels(win) / ratio)
    assert wide == pytest.approx([1.0, 2.0, 3.0])
    assert dash[0] == pytest.approx(5.0, abs=0.05) and dash[0] < dash[1] < dash[2]  # still dashes, not dots


def test_the_dragged_guide_the_measuring_line_and_a_picked_guide_grow_too(wall):
    win = wall

    def widths():
        assert win.click_at(0, 250)
        win._update_preview(96, 250)
        got = [win.plotter.actors[n].GetProperty().GetLineWidth() for n in ("preview_guide", "preview")]
        assert _is(win.plotter.actors["preview"], RED)
        win._cancel_drawing()
        return got

    thin = widths()
    for x in (2.0, 4.0):  # one is picked, one stays black
        win.project.add_guide_3d(np.array([x, 0.0, 1.0]), np.array([0.0, 0.0, 1.0]))
    win.render_guides()
    win.select_label("guide", 0)
    picked = win.plotter.actors["label_selection"].GetProperty().GetLineWidth()
    assert win.set_guide_thickness("thick")
    assert win.plotter.actors["label_selection"].GetProperty().GetLineWidth() > picked  # at once, still picked
    assert _dash_pixels(win, "label_selection") == pytest.approx(_dash_pixels(win), abs=0.05)
    assert all(b > a for a, b in zip(thin, widths()))


def test_guide_thickness_is_remembered(win):
    from postterra_sketchmapper import gui
    from postterra_sketchmapper.ui import store

    assert win.set_guide_thickness("medium")
    other = gui.MainWindow()
    assert _size_menu(other)["Medium"].isChecked()
    store.settings().setValue("guides/thickness", "enormous")  # a settings file changed by hand
    third = gui.MainWindow()
    assert _size_menu(third)["Thin"].isChecked()


def test_guide_thickness_can_be_typed(win):
    _name, run = win._more_runners["guidethickness"]
    assert run("Thick") and _size_menu(win)["Thick"].isChecked()
    assert not run("huge") and _size_menu(win)["Thick"].isChecked()  # says what can be typed, changes nothing


def test_the_short_menu_shows_guide_thickness_under_view():
    from postterra_sketchmapper.ui import simple_menu

    lines = next(lines for title, _icon, lines in simple_menu.LAYOUT if title == "View")
    at = lines.index("> Guide thickness")
    assert lines[at + 1:at + 4] == ("Guide thickness/Thin", "Guide thickness/Medium", "Guide thickness/Thick")
