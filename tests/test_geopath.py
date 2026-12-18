"""GeoPath: a road or path traced over the base map, as a strip face with its centre line (geopath.py,
ui/geopath_part.py)."""
import numpy as np
import pytest
from PySide6 import QtCore, QtGui, QtWidgets

from postterra_sketchmapper import face_make, geopath, lines3d
from postterra_sketchmapper.loaders import MeshPart


# ---------------------------------------------------------------------------------------------- the geometry
def test_typed_widths_and_lengths():
    assert geopath.parse_width("4w") == 4.0
    assert geopath.parse_width("4 W") == 4.0
    assert geopath.parse_width("350cmw") == pytest.approx(3.5)
    assert geopath.parse_width("12") is None and geopath.parse_width("move") is None
    with pytest.raises(ValueError):
        geopath.parse_width("0w")
    assert geopath.parse_length("12") == 12.0 and geopath.parse_length("850cm") == pytest.approx(8.5)
    assert geopath.parse_length("4w") is None and geopath.parse_length("move") is None


def test_a_level_strip_is_one_flat_face_with_square_ends_and_mitred_corners():
    s = geopath.make_strip([(0, 0), (10, 0), (10, 0.0001), (10, 10)], 4.0, z=1.5)
    assert s["plane"] is not None and abs(s["plane"].n[2]) == pytest.approx(1.0)
    assert s["area"] == pytest.approx(80.0) and s["length"] == pytest.approx(20.0)
    assert s["polygon"].bounds == pytest.approx((0.0, -2.0, 12.0, 10.0))
    assert np.allclose(s["centre"], [[0, 0, 1.5], [10, 0, 1.5], [10, 10, 1.5]])
    with pytest.raises(ValueError):
        geopath.make_strip([(1, 1), (1, 1)], 3.0)


def _hill(peak=5.0):
    """A ridge along y: 0 m at x = -50 and 50, *peak* at x = 0."""
    V = np.array([[-50, -50, 0], [0, -50, peak], [50, -50, 0], [-50, 50, 0], [0, 50, peak], [50, 50, 0]], float)
    F = np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]])
    return V, F


def test_surface_heights_and_the_strip_on_them():
    V = np.array([[-50, -50, 0], [50, -50, 10], [50, 50, 10], [-50, 50, 0]], float)
    sf = geopath.Surface(V, [[0, 1, 2], [0, 2, 3]])
    assert np.allclose(geopath.Surface(V, [[0, 1, 2], [0, 2, 3]]).z_at([[0, 0], [25, 3]]), [5.0, 7.5])
    assert np.isnan(sf.z_at([[100, 0]])[0])
    s = geopath.make_strip([(0, 0), (10, 0), (10, 10)], 4.0, heights=geopath.heights_of([sf]), z=0.0)
    assert s["plane"] is not None and s["plane"].n[0] < -0.05  # an even slope: still one flat face
    on = geopath.make_strip([(-20, 0), (20, 0)], 3.0, heights=geopath.heights_of([geopath.Surface(*_hill())]))
    assert on["plane"] is None  # over the ridge it bends
    P = on["parts"][0].vertices
    want = geopath.Surface(*_hill()).z_at(P[:, :2]) + geopath.LIFT
    assert np.allclose(P[:, 2], want, atol=1e-6) and P[:, 2].max() == pytest.approx(5.0 + geopath.LIFT, abs=1e-6)
    assert on["centre"][:, 2].max() > 4.9


# ---------------------------------------------------------------------------------------------- the tool
def _aim(win, position, focal, size=(800, 600)):
    win.plotter.ren_win.SetSize(*size)
    cam = win.plotter.camera
    cam.SetPosition(*position)
    cam.SetFocalPoint(*focal)
    cam.SetViewUp(0, 0, 1)
    win.plotter.renderer.ResetCameraClippingRange()
    win.plotter.render()


def _px(win, p):
    from postterra_sketchmapper.gui import _world_to_display

    return tuple(float(v) for v in _world_to_display(win.plotter, p, win.plotter.renderer))


@pytest.fixture
def win(qapp, monkeypatch):
    from postterra_sketchmapper import gui, osm
    from postterra_sketchmapper.ui.geopath_part import GeoPathPart

    def no_tiles(*_a, **_k):
        raise AssertionError("a test must not fetch map tiles")

    monkeypatch.setattr(osm, "fetch_tile", no_tiles)

    w = gui.MainWindow()  # (ui/more_tools.py gives it GeoPath)
    w.synchronous = True
    w._may_close = lambda *a: True
    w.gp_installed = ([s for s in w._more_specs if s[0] in ('geopath',)], {n: r for word, (n, r) in w._more_runners.items() if word == n and n in ('geopath',)})
    w._snap_step = lambda: 0.0
    w.osnap_on = False
    _aim(w, (10, -25, 45), (10, 8, 0))
    yield w
    w.close()


def _click(win, p):
    x, y = _px(win, (*p, 0.0) if len(p) == 2 else p)
    win._su_draw_move(x, y)
    return win.click_at(x, y)


def _roads(win):
    return [m for m in win.project.models if m.name.startswith(geopath.NAME) and not lines3d.is_lines(m)]


def _lines(win):
    return [m for m in lines3d.line_models(win.project) if m.name.startswith(geopath.LINE_NAME)]


def test_the_tool_is_there_and_the_command_starts_it(win):
    assert "geopath" in win.tool_actions and win.tool_labels["geopath"] == "GeoPath"
    assert win.tool_actions["geopath"].property("tablerIcon") == "geopath"
    tools = win._menu_named("Tools")
    assert win.tool_actions["geopath"] in tools.actions()
    specs, runs = win.gp_installed
    assert [s[0] for s in specs] == ["geopath"] and set(runs) == {"geopath"}
    win.set_mode("select")
    assert runs["geopath"]("5w") and win.click_mode == "geopath" and win._gp_width == 5.0


def test_clicks_and_enter_make_a_flat_strip_and_its_centre_line_in_one_undo_step(win):
    win.set_mode("geopath")
    prj = win.project
    undo0 = len(prj._undo)
    for p in [(0, 0), (12, 0), (12, 10)]:
        assert _click(win, p)
    assert win._tool_busy() and len(win._gp["pts"]) == 3
    assert "preview" in win.plotter.actors
    win.finish_polygon()  # Enter in the 3D view
    assert win._gp is None
    (road,), (line,) = _roads(win), _lines(win)
    assert str(road.source).startswith(face_make.SOURCE)
    plane, poly = face_make.face_of(road)  # one flat face, as drawn faces are: Push/Pull and Paint take it
    assert abs(plane.n[2]) == pytest.approx(1.0) and poly.area == pytest.approx(22 * 3.0, rel=0.01)
    (run, closed), = lines3d.runs_of(line)
    assert not closed and len(run) == 3 and np.allclose(run[[0, -1], :2], [[0, 0], [12, 10]], atol=0.05)
    assert len(prj._undo) == undo0 + 1
    assert win.selected_models == {road.id, line.id}
    win.undo()
    assert _roads(win) == [] and _lines(win) == []


def test_a_width_typed_right_after_makes_it_again_in_the_same_undo_step(win):
    win.set_mode("geopath")
    prj = win.project
    for p in [(0, 0), (10, 0)]:
        _click(win, p)
    win._cmd_submit("")  # Enter in the command line
    undo1 = len(prj._undo)
    assert face_make.face_of(_roads(win)[0])[1].area == pytest.approx(30.0, rel=0.01)
    win._cmd_submit("5w")
    (road,), (line,) = _roads(win), _lines(win)
    assert face_make.face_of(road)[1].area == pytest.approx(50.0, rel=0.01)
    assert len(prj._undo) == undo1
    win._cmd_submit("6w")
    assert face_make.face_of(_roads(win)[0])[1].area == pytest.approx(60.0, rel=0.01) and len(_lines(win)) == 1
    win.undo()
    assert _roads(win) == [] and _lines(win) == []


def test_a_width_typed_before_and_a_typed_length_for_the_next_point(win):
    win.set_mode("geopath")
    win._cmd_submit("4w")
    _click(win, (0, 0))
    x, y = _px(win, (8, 0, 0))
    win._su_draw_move(x, y)
    win._cmd_submit("15")  # 15 m the way the mouse points
    assert np.allclose(win._gp["pts"][-1], [15, 0], atol=0.05)
    win._cmd_submit("")
    road, = _roads(win)
    assert face_make.face_of(road)[1].area == pytest.approx(60.0, rel=0.01)


def test_backspace_takes_the_last_point_back_and_esc_cancels(win):
    win.set_mode("geopath")
    for p in [(0, 0), (6, 0), (6, 6)]:
        _click(win, p)
    key = QtGui.QKeyEvent(QtCore.QEvent.KeyPress, QtCore.Qt.Key_Backspace, QtCore.Qt.NoModifier)
    QtWidgets.QApplication.sendEvent(win.plotter.interactor, key)
    assert len(win._gp["pts"]) == 2 and np.allclose(win._gp["pts"][-1], [6, 0], atol=0.05)
    win.escape_pressed()
    assert win._gp is None and win.click_mode == "geopath" and _roads(win) == []
    assert "preview" not in win.plotter.actors


def test_a_double_click_ends_the_path(win):
    win.set_mode("geopath")
    _click(win, (0, 0))
    _click(win, (9, 3))
    _click(win, (9, 3))  # the second click of a double click
    assert win._gp is None and len(_roads(win)) == 1 and len(_lines(win)) == 1


def test_on_a_terrain_with_hills_the_strip_follows_it(win):
    prj = win.project
    V, F = _hill(4.0)
    from postterra_sketchmapper.project import ModelObject

    terrain = ModelObject(id=prj._next_model_id(), name="Terrain", parts=[MeshPart(V, F, color=(120, 160, 90))],
                          matrix=np.eye(4), source="sandbox:grid")
    prj.models.append(terrain)
    win._after_model_change()
    win.set_mode("geopath")
    for p in [(-8, 0), (8, 0)]:
        _click(win, (*p, geopath.Surface(V, F).z_at([p])[0]))
    win._cmd_submit("")
    road, = _roads(win)
    assert face_make.face_of(road) is None  # it bends over the ridge
    W, _F = road.world_mesh()
    want = geopath.Surface(V, F).z_at(W[:, :2]) + geopath.LIFT
    assert np.allclose(W[:, 2], want, atol=1e-6) and W[:, 2].max() == pytest.approx(4.0 + geopath.LIFT, abs=0.01)
    (run, _c), = lines3d.runs_of(_lines(win)[0])
    assert run[:, 2].max() > 3.9
    win.undo()
    assert _roads(win) == [] and prj.model(terrain.id) is not None


def test_over_the_map_with_hills_the_strip_takes_its_heights(win):
    import pyvista as pv

    from postterra_sketchmapper.ui import maplayer

    xs = np.linspace(-40, 40, 9)
    gx, gy = np.meshgrid(xs, xs)
    mesh = pv.StructuredGrid(gx, gy, 0.05 * gx + 2.0).extract_surface()  # an even slope, 2 m up at the middle
    win._map_drawn, win._map_hills = (mesh, None), True
    win.plotter.add_mesh(mesh, name=maplayer.MAP_NAME, pickable=False, reset_camera=False)
    win.set_mode("geopath")
    for p in [(0, 0), (10, 0)]:
        _click(win, (*p, 2.0 + 0.05 * p[0]))
    win._cmd_submit("")
    road, = _roads(win)
    plane, poly = face_make.face_of(road)  # an even slope: one flat face still
    W, _F = road.world_mesh()
    assert np.allclose(W[:, 2], 0.05 * W[:, 0] + 2.0 + geopath.LIFT, atol=1e-6)
    assert poly.area == pytest.approx(30.0, rel=0.01)


def test_push_pull_raises_the_strip_like_any_drawn_face(win):
    prj = win.project
    win.set_mode("geopath")
    for p in [(0, 0), (12, 0)]:
        _click(win, p)
    win._cmd_submit("")
    road, = _roads(win)
    win.set_mode("pushpull")
    n = len(prj._undo)
    assert win._begin_drag(*_px(win, (6, 1, 0)))
    win._drag_update(*_px(win, (6, 1, 2)))
    win._end_drag()
    assert len(prj._undo) == n + 1 and prj.model(road.id) is None and len(prj.buildings) == 1
    b = prj.buildings[0]
    assert b.area == pytest.approx(36.0, rel=0.01) and b.height > 0.5
