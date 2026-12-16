"""Regression tests for the Guideline / Tape Measure upward-drag measurement bug.

Verifies that dragging a guideline (line guide or guide point) or regular Tape Measure UP and
typing a distance + Enter always places it UP (even if the cursor moves toward the bottom command
bar or off the wall, or into open air above a wall/roof), while preserving downward drags,
horizontal drags, explicit negative distances, and all camera angles.
"""
import numpy as np
import pytest
from PySide6 import QtCore
from PySide6.QtCore import Qt

_KEEP = []


@pytest.fixture(scope="module")
def _base_win(qapp, tmp_path_factory):
    import os

    old_home = os.environ.get("POSTTERRA_HOME")
    os.environ["POSTTERRA_HOME"] = str(tmp_path_factory.mktemp("guide_bug_home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    yield w
    w._may_close = lambda: True
    w.close()
    w.deleteLater()  # the tidy-up after each test (conftest) leaves a window the whole file shares
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    if old_home is None:
        os.environ.pop("POSTTERRA_HOME", None)
    else:
        os.environ["POSTTERRA_HOME"] = old_home


@pytest.fixture
def win(_base_win, monkeypatch):
    w = _base_win
    w.new_scene()
    w._guide = None
    w._guide_mode = False
    w._tape_start = None
    w._axis_lock = None
    w._tape_last_dir = None
    w._suppress_preview_record = False
    w.set_mode("tape")
    yield w
    w._guide = None
    w._tape_start = None
    w._axis_lock = None
    w._tape_last_dir = None


def _camera_view(win, monkeypatch, pos=(5.0, -25.0, 12.0), focal=(5.0, 0.0, 2.0), parallel=False):
    import vtk

    rw = vtk.vtkRenderWindow()
    rw.SetOffScreenRendering(1)
    rw.SetSize(800, 600)
    ren = vtk.vtkRenderer()
    rw.AddRenderer(ren)
    cam = ren.GetActiveCamera()
    cam.SetPosition(*pos)
    cam.SetFocalPoint(*focal)
    cam.SetViewUp(0, 0, 1)
    if parallel:
        cam.SetParallelProjection(True)
        cam.SetParallelScale(12.0)
    ren.ResetCameraClippingRange()
    _KEEP.append(rw)
    monkeypatch.setattr(win, "_renderer_at", lambda x, y: ren)
    return ren


def _screen(win, p):
    from postterra_sketchmapper.gui import _world_to_display

    return _world_to_display(win.plotter, p, win._renderer_at(0, 0))


def _start_line_guide(win, z=0.0, anchor_x=5.0):
    win._guide = {"kind": "line", "a": np.array([0.0, 0.0]), "u": np.array([1.0, 0.0]), "z": float(z)}
    win._tape_start = np.array([float(anchor_x), 0.0, float(z)])


def _set_cursor(win, monkeypatch, x, y):
    monkeypatch.setattr(win.plotter.iren.interactor, "GetEventPosition", lambda: (int(x), int(y)))


# ---- 1. Line guide dragged UP along wall (and with Z-lock) -> mouse moves to bottom command bar ----
def test_line_guide_dragged_up_along_wall_then_mouse_moves_to_bottom_bar(win, monkeypatch):
    """Drag UP along a wall -> move mouse down to bottom command bar -> type '3' + Enter -> z + 3.0."""
    _camera_view(win, monkeypatch)
    _start_line_guide(win, z=0.0)

    up_xy = _screen(win, (5.0, 0.0, 1.5))
    bottom_xy = (400, 5)  # bottom command bar area (below the edge!)

    def fake_tape_point(x, y):
        if y > 100:
            return np.array([5.0, 0.0, 1.5])  # on the wall straight above the edge
        return np.array([5.0, -6.0, 0.0])  # ground in front of the wall near bottom of viewport

    monkeypatch.setattr(win, "_tape_point", fake_tape_point)
    monkeypatch.setattr(win, "_ground_point", lambda x, y: np.array([5.0, -6.0, 0.0]))

    # User drags UP along wall
    win._guide_preview(*up_xy)
    assert win._guide["last_up"] is True
    assert win._guide["last_val"] == pytest.approx(1.5)

    # Mouse moves down to the command bar at bottom of window before Enter
    _set_cursor(win, monkeypatch, *bottom_xy)
    win._cmd_submit("3")

    assert len(win.guides) == 1
    g = win.guides[-1]
    assert g["z"] == pytest.approx(3.0)
    assert np.allclose(g["p"], [0.0, 0.0])


def test_line_guide_dragged_up_with_z_lock_then_mouse_moves_to_bottom_bar(win, monkeypatch):
    """Z-lock drag UP -> mouse moves down to bottom command bar (negative ray rise) -> type '3' -> z + 3.0."""
    _camera_view(win, monkeypatch)
    _start_line_guide(win, z=0.0)
    assert win.arrow_lock(Qt.Key_Up)

    up_xy = _screen(win, (5.0, 0.0, 2.0))
    bottom_xy = _screen(win, (5.0, 0.0, -4.0))

    # User drags UP with blue Z-lock
    win._guide_preview(*up_xy)
    assert win._guide["last_up"] is True
    assert win._guide["last_val"] > 0.0

    # Mouse moves down toward command bar (where live ray would give negative rise!)
    _set_cursor(win, monkeypatch, *bottom_xy)
    win._cmd_submit("3")

    assert len(win.guides) == 1
    g = win.guides[-1]
    assert g["z"] == pytest.approx(3.0)
    assert np.allclose(g["p"], [0.0, 0.0])


# ---- 2. Line guide dragged UP above an edge into open air ----
def test_line_guide_dragged_up_past_wall_into_open_air(win, monkeypatch):
    """Drag UP along a wall, then continue past the top into open air -> type '2.5' -> z + 2.5."""
    _camera_view(win, monkeypatch, pos=(5.0, -20.0, 10.0), focal=(5.0, 0.0, 2.0))
    _start_line_guide(win, z=0.0)

    wall_xy = _screen(win, (5.0, 0.0, 1.5))
    air_xy = _screen(win, (5.0, 0.0, 4.5))

    # First on wall, then in open air where _tape_point misses the building and hits distant ground
    def fake_tape_point(x, y):
        if y <= wall_xy[1] + 5:
            return np.array([5.0, 0.0, 1.5])
        return np.array([5.0, 16.0, 0.0])  # distant ground behind building

    monkeypatch.setattr(win, "_tape_point", fake_tape_point)
    monkeypatch.setattr(win, "_ground_point", lambda x, y: np.array([5.0, 16.0, 0.0]))

    win._guide_preview(*wall_xy)
    win._guide_preview(*air_xy)
    assert win._guide["up"] is True
    assert win._guide["last_up"] is True
    assert win._guide["last_val"] > 3.0

    _set_cursor(win, monkeypatch, *air_xy)
    win._cmd_submit("2.5")

    assert len(win.guides) == 1
    assert win.guides[-1]["z"] == pytest.approx(2.5)
    assert np.allclose(win.guides[-1]["p"], [0.0, 0.0])


def test_line_guide_dragged_up_from_roof_edge_into_open_air(win, monkeypatch):
    """Roof edge (z=3.0): drag UP into open air without Up-arrow (ray hits distant ground) -> type '2.5' -> z = 5.5."""
    _camera_view(win, monkeypatch, pos=(5.0, -20.0, 10.0), focal=(5.0, 0.0, 3.0))
    _start_line_guide(win, z=3.0)

    air_xy = _screen(win, (5.0, 0.0, 5.0))
    # Ray misses the roof and hits distant ground at z=0.0 (even with small off!)
    monkeypatch.setattr(win, "_tape_point", lambda x, y: np.array([5.0, 0.05, 0.0]))
    monkeypatch.setattr(win, "_ground_point", lambda x, y: np.array([5.0, 20.0, 0.0]))

    win._guide_preview(*air_xy)
    assert win._guide["up"] is True
    assert win._guide["last_up"] is True
    assert win._guide["last_val"] == pytest.approx(2.0, abs=0.1)

    _set_cursor(win, monkeypatch, 400, 5)  # move mouse to bottom bar
    win._cmd_submit("2.5")

    assert len(win.guides) == 1
    assert win.guides[-1]["z"] == pytest.approx(5.5)
    assert np.allclose(win.guides[-1]["p"], [0.0, 0.0])


def test_line_guide_dragged_up_into_open_sky_from_ground_edge(win, monkeypatch):
    """Low-angle view: drag UP from ground edge above horizon (no ground hit) -> type '2.5' -> z = 2.5."""
    _camera_view(win, monkeypatch, pos=(5.0, -15.0, 1.8), focal=(5.0, 0.0, 2.0))
    _start_line_guide(win, z=0.0)

    sky_xy = _screen(win, (5.0, 0.0, 3.2))
    monkeypatch.setattr(win, "_tape_point", lambda x, y: None)
    monkeypatch.setattr(win, "_ground_point", lambda x, y: None)

    win._guide_preview(*sky_xy)
    assert win._guide["up"] is True
    assert win._guide["last_val"] == pytest.approx(3.2, abs=0.1)

    _set_cursor(win, monkeypatch, 400, 5)
    win._cmd_submit("2.5")

    assert len(win.guides) == 1
    assert win.guides[-1]["z"] == pytest.approx(2.5)
    assert np.allclose(win.guides[-1]["p"], [0.0, 0.0])


# ---- 3. Line guide dragged DOWN -> type '1.5' -> z - 1.5 ----
def test_line_guide_dragged_down_along_wall_places_below(win, monkeypatch):
    """Roof edge (z=3.0): drag DOWN along wall -> move mouse away -> type '1.5' -> z = 1.5."""
    _camera_view(win, monkeypatch, pos=(5.0, -20.0, 6.0), focal=(5.0, 0.0, 2.0))
    _start_line_guide(win, z=3.0)

    down_xy = _screen(win, (5.0, 0.0, 1.2))
    monkeypatch.setattr(win, "_tape_point", lambda x, y: np.array([5.0, 0.0, 1.2]))
    monkeypatch.setattr(win, "_ground_point", lambda x, y: np.array([5.0, -2.0, 0.0]))

    win._guide_preview(*down_xy)
    assert win._guide["last_up"] is True
    assert win._guide["last_val"] == pytest.approx(-1.8)

    # Even if cursor later moves elsewhere
    monkeypatch.setattr(win, "_tape_point", lambda x, y: np.array([5.0, 4.0, 0.0]))
    _set_cursor(win, monkeypatch, 400, 500)
    win._cmd_submit("1.5")

    assert len(win.guides) == 1
    assert win.guides[-1]["z"] == pytest.approx(1.5)
    assert np.allclose(win.guides[-1]["p"], [0.0, 0.0])


def test_line_guide_dragged_down_with_z_lock_places_below(win, monkeypatch):
    """Ground edge (z=0.0): Z-lock drag DOWN -> type '1.5' -> z = -1.5."""
    _camera_view(win, monkeypatch)
    _start_line_guide(win, z=0.0)
    assert win.arrow_lock(Qt.Key_Up)

    down_xy = _screen(win, (5.0, 0.0, -2.0))
    win._guide_preview(*down_xy)
    assert win._guide["last_up"] is True
    assert win._guide["last_val"] < 0.0

    # Move cursor above edge without previewing; typed '1.5' still follows dragged DOWN direction
    _set_cursor(win, monkeypatch, *_screen(win, (5.0, 0.0, 4.0)))
    win._cmd_submit("1.5")

    assert len(win.guides) == 1
    assert win.guides[-1]["z"] == pytest.approx(-1.5)


# ---- 4. Line guide dragged horizontally on ground -> mouse moves to command bar -> type '4' ----
@pytest.mark.parametrize("drag_y, want_y", [(2.0, 4.0), (-2.0, -4.0)])
def test_line_guide_dragged_horizontally_then_mouse_moves_to_command_bar(win, monkeypatch, drag_y, want_y):
    """Horizontal ground drag on either side -> mouse moves to opposite side/command bar -> type '4' -> 4.0m on dragged side."""
    _start_line_guide(win, z=0.0)

    monkeypatch.setattr(win, "_tape_point", lambda x, y: np.array([5.0, drag_y, 0.0]))
    monkeypatch.setattr(win, "_ground_point", lambda x, y: np.array([5.0, drag_y, 0.0]))
    win._guide_preview(400, 300)
    assert win._guide["last_up"] is False
    assert win._guide["last_val"] == pytest.approx(drag_y)

    # Mouse moves to command bar on the opposite side of the edge
    monkeypatch.setattr(win, "_tape_point", lambda x, y: np.array([5.0, -drag_y * 5.0, 0.0]))
    monkeypatch.setattr(win, "_ground_point", lambda x, y: np.array([5.0, -drag_y * 5.0, 0.0]))
    _set_cursor(win, monkeypatch, 400, 5)
    win._cmd_submit("4")

    assert len(win.guides) == 1
    g = win.guides[-1]
    assert g["z"] == pytest.approx(0.0)
    assert np.allclose(g["p"], [0.0, want_y])


# ---- 5. Guide point dragged UP (+Z) -> mouse moves away -> type '2' -> start_z + 2.0 ----
def test_guide_point_dragged_up_then_mouse_moves_away(win, monkeypatch):
    """Guide point dragged UP (+Z) on wall -> mouse moves down to bottom bar -> type '2' -> start_z + 2.0."""
    win._guide = {"kind": "point", "start": np.array([2.0, 3.0, 1.0])}
    win._tape_start = np.array([2.0, 3.0, 1.0])

    monkeypatch.setattr(win, "_tape_point", lambda x, y: np.array([2.0, 3.0, 2.4]))
    win._guide_preview(400, 420)
    assert np.allclose(win._guide["last_dir"], [0.0, 0.0, 1.0])

    # Mouse moves down to bottom command bar (below start_z and off-axis)
    monkeypatch.setattr(win, "_tape_point", lambda x, y: np.array([2.0, -5.0, 0.0]))
    _set_cursor(win, monkeypatch, 400, 5)
    win._cmd_submit("2")

    assert len(win.guide_points) == 1
    assert np.allclose(win.guide_points[-1], [2.0, 3.0, 3.0])


def test_guide_point_dragged_up_with_z_lock_then_mouse_moves_to_bottom_bar(win, monkeypatch):
    """Guide point dragged UP with Z-lock -> mouse moves to bottom bar -> type '2' -> start_z + 2.0."""
    _camera_view(win, monkeypatch, pos=(2.0, -20.0, 10.0), focal=(2.0, 3.0, 1.0))
    win._guide = {"kind": "point", "start": np.array([2.0, 3.0, 1.0])}
    win._tape_start = np.array([2.0, 3.0, 1.0])
    assert win.arrow_lock(Qt.Key_Up)

    win._guide_preview(*_screen(win, (2.0, 3.0, 2.5)))
    assert np.allclose(win._guide["last_dir"], [0.0, 0.0, 1.0])

    # Move cursor below start_z without previewing
    _set_cursor(win, monkeypatch, *_screen(win, (2.0, 3.0, -4.0)))
    win._cmd_submit("2")

    assert len(win.guide_points) == 1
    assert np.allclose(win.guide_points[-1], [2.0, 3.0, 3.0])


# ---- 6. Explicit negative typed distance goes opposite to dragged direction (SketchUp convention) ----
def test_explicit_negative_distance_reverses_dragged_direction(win, monkeypatch):
    # Dragged UP -> type '-2' -> goes DOWN (z - 2.0)
    _start_line_guide(win, z=3.0)
    monkeypatch.setattr(win, "_tape_point", lambda x, y: np.array([5.0, 0.0, 4.5]))
    win._guide_preview(400, 420)
    win._cmd_submit("-2")
    assert win.guides[-1]["z"] == pytest.approx(1.0)

    # Dragged DOWN -> type '-2' -> goes UP (z + 2.0)
    _start_line_guide(win, z=3.0)
    monkeypatch.setattr(win, "_tape_point", lambda x, y: np.array([5.0, 0.0, 1.5]))
    win._guide_preview(400, 200)
    win._cmd_submit("-2")
    assert win.guides[-1]["z"] == pytest.approx(5.0)

    # Guide point dragged UP -> type '-2' -> start_z - 2.0
    win._guide = {"kind": "point", "start": np.array([2.0, 3.0, 4.0])}
    win._tape_start = np.array([2.0, 3.0, 4.0])
    monkeypatch.setattr(win, "_tape_point", lambda x, y: np.array([2.0, 3.0, 5.5]))
    win._guide_preview(400, 420)
    win._cmd_submit("-2")
    assert np.allclose(win.guide_points[-1], [2.0, 3.0, 2.0])


# ---- 7. Regular Tape Measure (non-guide) upward drag -> mouse moves to bottom bar -> type length ----
def test_regular_tape_measure_dragged_up_then_mouse_moves_to_bottom_bar(win, monkeypatch):
    _camera_view(win, monkeypatch, pos=(1.0, -20.0, 10.0), focal=(1.0, 1.0, 1.0))

    # Case A: Z-locked upward drag -> mouse moves below start -> type '3' -> base_z + 3.0
    assert win._tape_at((1.0, 1.0, 0.0))
    assert win.arrow_lock(Qt.Key_Up)
    win._update_preview(*_screen(win, (1.0, 1.0, 2.0)))
    _set_cursor(win, monkeypatch, *_screen(win, (1.0, 1.0, -4.0)))
    win._cmd_submit("3")
    m = win.project.measurements[-1]
    assert np.allclose(m["a"], [1.0, 1.0, 0.0])
    assert np.allclose(m["b"], [1.0, 1.0, 3.0])

    # Case B: Unlocked upward wall drag -> mouse moves down to bottom bar -> type '2.5' -> base_z + 2.5
    assert win._tape_at((1.0, 1.0, 0.0))
    monkeypatch.setattr(win, "_tape_point", lambda x, y: np.array([1.0, 1.0, 1.4]))
    win._update_preview(400, 420)
    monkeypatch.setattr(win, "_tape_point", lambda x, y: np.array([1.0, -5.0, 0.0]))
    _set_cursor(win, monkeypatch, 400, 5)
    win._cmd_submit("2.5")
    m2 = win.project.measurements[-1]
    assert np.allclose(m2["a"], [1.0, 1.0, 0.0])
    assert np.allclose(m2["b"], [1.0, 1.0, 2.5])


# ---- 8. Camera angles: dragging visually UP on screen ALWAYS gives positive +Z rise ----
@pytest.mark.parametrize("pos, parallel", [
    ((5.0, -25.0, 12.0), False),   # Front perspective
    ((5.0, 25.0, 12.0), False),    # Back perspective
    ((-20.0, 0.0, 12.0), False),   # Left perspective
    ((30.0, 0.0, 12.0), False),    # Right perspective
    ((22.0, -18.0, 15.0), False),  # Iso perspective
    ((-15.0, 18.0, 15.0), False),  # Opposite iso perspective
    ((5.0, -25.0, 12.0), True),    # Front parallel
    ((22.0, -18.0, 15.0), True),   # Iso parallel
])
def test_dragging_visually_up_gives_positive_z_from_any_camera_angle(win, monkeypatch, pos, parallel):
    _camera_view(win, monkeypatch, pos=pos, focal=(5.0, 0.0, 1.0), parallel=parallel)
    _start_line_guide(win, z=0.0, anchor_x=5.0)
    assert win.arrow_lock(Qt.Key_Up)

    ax, ay = _screen(win, (5.0, 0.0, 0.0))
    # Move visually UP by 60 display pixels (VTK display y increases upward)
    rise = win._guide_rise(win._guide, ax, ay + 60)
    assert rise is not None and rise > 0.0
    # Move visually DOWN by 60 display pixels
    drop = win._guide_rise(win._guide, ax, ay - 60)
    assert drop is not None and drop < 0.0


def test_small_upward_drag_below_grid_snap_still_records_up_direction(win, monkeypatch):
    """Even a small 0.15 m upward drag (which snaps to 0.0 under default 0.5 m grid snap) records up direction."""
    _camera_view(win, monkeypatch)
    _start_line_guide(win, z=0.0)
    monkeypatch.setattr(win, "_tape_point", lambda x, y: np.array([5.0, 0.0, 0.15]))
    monkeypatch.setattr(win, "_ground_point", lambda x, y: np.array([5.0, -5.0, 0.0]))

    win._guide_preview(400, 320)
    assert win._guide["last_up"] is True
    assert win._guide["last_val"] == pytest.approx(0.15)

    # Mouse moves to bottom bar (below edge) -> type '3' -> still goes UP to z = 3.0!
    monkeypatch.setattr(win, "_tape_point", lambda x, y: np.array([5.0, -5.0, 0.0]))
    _set_cursor(win, monkeypatch, 400, 5)
    win._cmd_submit("3")
    assert len(win.guides) == 1
    assert win.guides[-1]["z"] == pytest.approx(3.0)



def test_a_roof_edge_guide_goes_out_not_up_when_seen_from_above(win, monkeypatch):
    """In the Top view a guide pulled out from a roof's edge went UP the typed distance: from above, the mouse only
    shows out. The line must land 5 m out from the edge, at the roof's height."""
    from shapely.geometry import box

    win.project.add_building(box(0, 0, 6, 4), 3.0, base_z=0.0)
    win._after_model_change(select=[])
    _camera_view(win, monkeypatch, pos=(3.0, 1.9, 60.0), focal=(3.0, 2.0, 0.0))
    g = win._guide = {"kind": "line", "a": np.array([0.0, 0.0]), "u": np.array([1.0, 0.0]), "z": 3.0}
    win._tape_start = np.array([3.0, 0.0, 3.0])
    x, y = _screen(win, (3.0, -3.0, 0.0))[:2]
    assert win._guide_rise(g, x, y) is None
