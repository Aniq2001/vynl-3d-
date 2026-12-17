"""Moving round the model as in SketchUp, and SketchUp's keys for it.

* The mouse wheel zooms towards what is under the mouse, with no limit. Each notch goes a fifth of the way to the
  surface there: it slows near a face but never sticks, and once at the face it carries on through it to what is
  behind (or on into the sky). Zooming out has no end either. Plan and other flat views zoom about the mouse too.
* The middle button orbits about the point it is pressed on, keeping the horizon level; Shift+middle pans, so the
  point under the mouse stays under the mouse; a double click with the middle button centres the view on that point.
  Dragging with the right button pans too: the view moves right, left, up and down with the mouse.
* Left-dragging where no tool takes the mouse still orbits (Shift pans), with the same level-horizon orbit.
* Orbit (O), Pan (H), Zoom (Z) and Zoom Window (Ctrl+Shift+W) are tools of their own, as in SketchUp; Zoom Extents
  (Shift+Z) fits everything. K shows the edges behind faces (X-ray), Ctrl+A / Ctrl+T select all / nothing, Shift+S
  searches the commands.
* Esc stops what the tool is in the middle of and stays in the tool, as in SketchUp. With nothing going on it goes
  back to Select, and in Select it closes the group or component being edited.

The camera moves are plain functions of a vtkCamera (zoom_camera, orbit_camera, pan_camera, centre_camera,
zoom_window_camera), so they are tested without a window. NavigationTools is mixed into MainWindow (gui.py)."""
from __future__ import annotations

import math
import time

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from . import graphics, motion
from .su_keys import free_orbit_camera  # Orbit with Alt held: no gravity

ZOOM_STEP = 0.2  # a wheel notch goes this part of the way to what is under the mouse
ORBIT_DEGREES = 200.0  # a drag across the whole view turns it this far (as the old camera control did)
DRAG_ZOOM_PX = 25.0  # a Zoom tool drag of this many pixels is one wheel notch
MAX_PITCH = 89.5  # degrees: the orbit stops just short of looking straight up or down, so the horizon stays level
MIN_SCALE, MAX_SCALE = 1e-3, 1e7  # half the height of a flat (parallel) view, in metres
REUSE_PX = 3  # wheel notches this close to the last one zoom on to the same point without looking again
REUSE_SECONDS = 0.8
WHEEL_REST_MS = 250  # the turning wheel counts as moving the camera until it has rested this long (as ui/lod.py)
WHEEL_TAU = 0.045  # seconds: exponential smoothing time constant for discrete mouse-wheel zoom (~130 ms settle)
TRANSITION_MS = 190  # ms: smooth camera glide for middle-double-click centre and Zoom Window
CAMERA_MODES = ("orbit", "pan", "zoom", "zoomwin")
CAMERA_CURSORS = {"orbit": Qt.SizeAllCursor, "pan": Qt.OpenHandCursor, "zoom": Qt.SizeVerCursor,
                  "zoomwin": Qt.CrossCursor}
_EARLY, _LATE = 20.0, 5.0  # observer priorities: before the tools (10), and after them
_FIRST = 50.0  # before every tool (the highest, the right-click menu, is 30)
FRAME_RATES = {"high": 60.0, "balanced": 45.0, "low": 30.0}


class FramePacer(QtCore.QObject):
    """Coalesce camera renders to the display's useful frame budget.

    A mouse move can arrive several times between two frames. Rendering each one makes a slow laptop spend the
    next event loop turn waiting for OpenGL, so the latest camera position is drawn once per budget instead.
    """

    def __init__(self, parent, render, fps: float):
        super().__init__(parent)
        self._render = render
        self._interval = 1.0 / max(1.0, float(fps))
        self._last = None
        self._pending = False
        self._timer = QtCore.QTimer(self, singleShot=True, timeout=self._draw_pending)
        self._timer.setTimerType(Qt.PreciseTimer)

    def request(self) -> None:
        now = time.perf_counter()
        if self._last is None or now - self._last >= self._interval:
            self._draw()
            return
        self._pending = True
        if not self._timer.isActive():
            self._timer.start(max(1, round((self._interval - (now - self._last)) * 1000)))

    def flush(self) -> None:
        """Draw the latest queued position, if there is one."""
        self._timer.stop()
        if self._pending:
            self._draw()

    def cancel(self) -> None:
        """Drop any queued render without drawing."""
        self._timer.stop()
        self._pending = False

    def mark_drawn(self) -> None:
        """Note that an external render just occurred, avoiding a redundant back-to-back frame."""
        self._timer.stop()
        self._pending = False
        self._last = time.perf_counter()

    def set_fps(self, fps: float) -> None:
        self._interval = 1.0 / max(1.0, float(fps))

    def _draw_pending(self) -> None:
        if self._pending:
            self._draw()

    def _draw(self) -> None:
        self._pending = False
        self._last = time.perf_counter()
        self._render()


def _unit(v):
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def _rotate(v, axis, angle):
    """*v* turned by *angle* (radians) about the unit *axis* (Rodrigues)."""
    k = _unit(axis)
    v = np.asarray(v, float)
    c, s = math.cos(angle), math.sin(angle)
    return v * c + np.cross(k, v) * s + k * float(np.dot(k, v)) * (1.0 - c)


def _frame(cam):
    """(position, focal point, direction of view, screen right, screen up) of a vtkCamera."""
    c = np.array(cam.GetPosition(), float)
    f = np.array(cam.GetFocalPoint(), float)
    dop = _unit(f - c)
    right = _unit(np.cross(dop, cam.GetViewUp()))
    return c, f, dop, right, np.cross(right, dop)


def _place(cam, c, f):
    cam.SetPosition(*map(float, c))
    cam.SetFocalPoint(*map(float, f))


def zoom_camera(cam, target, notches: float, floor: float, step: float = ZOOM_STEP) -> float:
    """Zoom *cam* towards the world point *target* (notches > 0) or away from it (< 0), keeping it on the same pixel.

    A perspective camera moves along its line to the target by *step* of the distance per notch, but never by less
    than *step* x *floor*: near a face it slows, then goes through. A flat view changes its scale. The direction of
    view does not change; the focal point is put at the target's depth (at least *floor* ahead), so orbiting the
    old way and fitting still work. Returns how far ahead the target is now (negative once passed)."""
    factor = (1.0 - step) ** float(notches)
    c, f, dop, _r, _u = _frame(cam)
    p = np.asarray(target, float)
    if cam.GetParallelProjection():
        old = cam.GetParallelScale()
        scale = min(max(old * factor, MIN_SCALE), MAX_SCALE)
        off = (p - f) - float(np.dot(p - f, dop)) * dop  # the target's offset from the middle of the view
        move = off * (1.0 - scale / old)
        cam.SetParallelScale(scale)
        _place(cam, c + move, f + move)
        return float(np.dot(p - c, dop))
    v = p - c
    d = float(np.linalg.norm(v))
    if d > 1e-12 and float(np.dot(v, dop)) > 0:
        u = v / d
    else:  # already at or past the target: straight on
        u, d = dop, floor
    travel = (1.0 - factor) * max(d, floor)
    c2 = c + travel * u
    depth = max(float(np.dot(p - c2, dop)), floor)
    _place(cam, c2, c2 + depth * dop)
    return float(np.dot(p - c2, u))


def orbit_camera(cam, pivot, azimuth: float, elevation: float):
    """Turn *cam* about *pivot*: *azimuth* degrees round the vertical, then *elevation* degrees up over it (the
    camera rises, looking further down). The horizon stays level and the view never tips over the top."""
    z = np.array([0.0, 0.0, 1.0])
    p = np.asarray(pivot, float)
    c, f, _dop, _r, _u = _frame(cam)
    a = math.radians(azimuth)
    c, f = p + _rotate(c - p, z, a), p + _rotate(f - p, z, a)
    up = _rotate(np.array(cam.GetViewUp(), float), z, a)
    dop = _unit(f - c)
    right = np.cross(dop, z)
    if np.linalg.norm(right) < 1e-6:  # looking straight down (a plan view): the screen's right
        right = np.cross(dop, up)
    right = _unit(right)
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, float(dop[2])))))
    e = max(pitch - MAX_PITCH, min(pitch + MAX_PITCH, float(elevation)))  # the new pitch is pitch - e
    t = math.radians(e)
    c, f = p + _rotate(c - p, -right, t), p + _rotate(f - p, -right, t)
    _place(cam, c, f)
    cam.SetViewUp(0.0, 0.0, 1.0)
    cam.OrthogonalizeViewUp()


def pan_camera(cam, dx: float, dy: float, depth: float, view_px: tuple):
    """Slide *cam* so that what is *depth* ahead moves *dx*, *dy* pixels with the mouse (y up), in a view of
    *view_px* = (width, height) pixels."""
    c, f, _dop, right, up = _frame(cam)
    w, h = view_px
    if cam.GetParallelProjection():
        per_px = 2.0 * cam.GetParallelScale() / max(h, 1)
    else:
        span = w if cam.GetUseHorizontalViewAngle() else h
        per_px = 2.0 * max(depth, 1e-6) * math.tan(math.radians(cam.GetViewAngle()) / 2.0) / max(span, 1)
    move = -(dx * right + dy * up) * per_px
    _place(cam, c + move, f + move)


def centre_camera(cam, point) -> bool:
    """Slide *cam* (not turning it) so that *point* is in the middle of the view; False if it is behind."""
    c, _f, dop, _r, _u = _frame(cam)
    p = np.asarray(point, float)
    depth = float(np.dot(p - c, dop))
    if depth <= 1e-9:
        return False
    c2 = c + (p - (c + depth * dop))
    _place(cam, c2, c2 + depth * dop)
    return True


def zoom_window_camera(cam, point, fraction: float):
    """Zoom Window: bring *point* to the middle, then zoom in so that a box *fraction* of the view's size fills it."""
    if not centre_camera(cam, point):
        return False
    fraction = min(max(float(fraction), 1e-4), 1.0)
    if cam.GetParallelProjection():
        cam.SetParallelScale(min(max(cam.GetParallelScale() * fraction, MIN_SCALE), MAX_SCALE))
        return True
    c, _f, dop, _r, _u = _frame(cam)
    depth = float(np.dot(np.asarray(point, float) - c, dop))
    c2 = c + dop * depth * (1.0 - fraction)
    _place(cam, c2, c2 + dop * depth * fraction)
    return True


def camera_state(cam) -> dict:
    """Snapshot a vtkCamera's pose so it can be smoothly interpolated."""
    return {
        "pos": np.array(cam.GetPosition(), float),
        "focal": np.array(cam.GetFocalPoint(), float),
        "up": _unit(np.array(cam.GetViewUp(), float)),
        "parallel": bool(cam.GetParallelProjection()),
        "scale": float(cam.GetParallelScale()),
    }


def interpolate_camera(cam, start: dict, end: dict, t: float, ease: bool = True) -> None:
    """Blend *cam* from *start* to *end* at progress *t* in [0, 1] (OutCubic eased by default)."""
    u = min(1.0, max(0.0, float(t)))
    if ease and 0.0 < u < 1.0:
        inv = 1.0 - u
        u = 1.0 - inv * inv * inv
    focal = start["focal"] + (end["focal"] - start["focal"]) * u
    v0 = start["pos"] - start["focal"]
    v1 = end["pos"] - end["focal"]
    r0 = float(np.linalg.norm(v0))
    r1 = float(np.linalg.norm(v1))
    pos = start["pos"] + (end["pos"] - start["pos"]) * u
    if r0 > 1e-9 and r1 > 1e-9 and 0.0 < u < 1.0:
        d0 = v0 / r0
        d1 = v1 / r1
        dot = float(np.clip(np.dot(d0, d1), -1.0, 1.0))
        if dot < -0.95:
            # Nearly opposite views (e.g. Front <-> Back, Left <-> Right, Top <-> Bottom):
            # swing smoothly around the focal point instead of collapsing through pos == focal.
            if dot > -1.0 + 1e-6:
                omega = math.acos(dot)
                sin_o = math.sin(omega)
                d = (math.sin((1.0 - u) * omega) * d0 + math.sin(u * omega) * d1) / sin_o
            else:
                if abs(float(d0[2])) < 0.9:
                    perp = _unit(np.cross(np.array([0.0, 0.0, 1.0]), d0))
                else:
                    perp = _unit(np.cross(start["up"], d0))
                    if float(np.linalg.norm(perp)) < 1e-6:
                        perp = np.array([1.0, 0.0, 0.0])
                theta = math.pi * u
                d = math.cos(theta) * d0 + math.sin(theta) * perp
            pos = focal + d * (r0 + (r1 - r0) * u)
    up_raw = start["up"] + (end["up"] - start["up"]) * u
    up = _unit(up_raw) if float(np.linalg.norm(up_raw)) > 1e-6 else _unit(start["up"])
    _place(cam, pos, focal)
    if float(np.linalg.norm(up)) > 1e-9:
        cam.SetViewUp(*map(float, up))
    cam.OrthogonalizeViewUp()
    if end.get("parallel") or cam.GetParallelProjection():
        s0 = max(MIN_SCALE, float(start["scale"]))
        s1 = max(MIN_SCALE, float(end["scale"]))
        scale = s0 * ((s1 / s0) ** u)
        cam.SetParallelScale(min(max(scale, MIN_SCALE), MAX_SCALE))


class SmoothWheelZoom(QtCore.QObject):
    """Glides discrete mouse-wheel notches into smooth 60 fps zoom steps without altering zoom_at()'s exact math."""

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self._remaining = 0.0
        self._pos = (0, 0)
        self._last_t = None
        self._timer = QtCore.QTimer(self, interval=16, timeout=self._tick)
        self._timer.setTimerType(Qt.PreciseTimer)

    def is_active(self) -> bool:
        return self._timer.isActive()

    def push(self, x: int, y: int, notches: float) -> None:
        # Reversing scroll direction cancels residual momentum immediately for crisp control
        if self._remaining and (self._remaining > 0) != (notches > 0):
            self._remaining = 0.0
        self._pos = (x, y)
        self._remaining += float(notches)
        if not self._timer.isActive():
            self._last_t = time.perf_counter()
            # Apply the initial slice immediately so the first frame responds with zero input lag
            step = self._remaining * 0.34
            self._remaining -= step
            self.win.zoom_at(x, y, step)
            if abs(self._remaining) >= 0.015:
                self._timer.start()
            else:
                if abs(self._remaining) > 1e-6:
                    self.win.zoom_at(x, y, self._remaining)
                self._remaining = 0.0

    def stop(self) -> None:
        self._timer.stop()
        self._remaining = 0.0
        self._last_t = None

    def _tick(self) -> None:
        if abs(self._remaining) < 0.015:
            rem = self._remaining
            self.stop()
            if abs(rem) > 1e-6:
                self.win.zoom_at(self._pos[0], self._pos[1], rem)
            return
        now = time.perf_counter()
        dt = min(0.05, max(0.004, now - (self._last_t or now)))
        self._last_t = now
        alpha = 1.0 - math.exp(-dt / WHEEL_TAU)
        step = self._remaining * alpha
        self._remaining -= step
        self.win.zoom_at(self._pos[0], self._pos[1], step)


class CameraAnimator(QtCore.QObject):
    """Smooth, interruptible OutCubic camera transitions (middle double-click centre, Zoom Window)."""

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self._ren = None
        self._start = None
        self._end = None
        self._t0 = 0.0
        self._duration = TRANSITION_MS / 1000.0
        self._ahead = None
        self._timer = QtCore.QTimer(self, interval=16, timeout=self._tick)
        self._timer.setTimerType(Qt.PreciseTimer)

    def is_active(self) -> bool:
        return self._timer.isActive()

    def animate_to(self, ren, end_state: dict, ms: int = TRANSITION_MS, ahead=None) -> None:
        self.cancel()
        cam = ren.GetActiveCamera()
        if not motion.enabled() or ms <= 0 or graphics.current().level == "low":
            interpolate_camera(cam, camera_state(cam), end_state, 1.0, ease=False)
            self.win._nav_done(ren, ahead)
            return
        self._ren = ren
        self._start = camera_state(cam)
        self._end = end_state
        self._ahead = ahead
        self._duration = max(0.016, float(ms) / 1000.0)
        self._t0 = time.perf_counter()
        self.win._camera_moving(True)
        self._timer.start()
        self._tick()

    def cancel(self) -> None:
        was_active = self._timer.isActive()
        self._timer.stop()
        self._ren = self._start = self._end = self._ahead = None
        if was_active:
            self.win._camera_moving(False)

    def _tick(self) -> None:
        if self._ren is None or self._start is None or self._end is None:
            self.cancel()
            return
        t = (time.perf_counter() - self._t0) / self._duration
        cam = self._ren.GetActiveCamera()
        if t >= 1.0:
            ren, end, ahead = self._ren, self._end, self._ahead
            self._timer.stop()
            self._ren = self._start = self._end = self._ahead = None
            interpolate_camera(cam, end, end, 1.0, ease=False)
            self.win._camera_moving(False)
            self.win._nav_done(ren, ahead)
            self.win._nav_pacer.flush()
            return
        interpolate_camera(cam, self._start, self._end, t, ease=True)
        self.win._nav_done(self._ren, self._ahead)


def _addr(obj) -> str:
    return obj.GetAddressAsString("vtkObject")


class _WheelToZoom(QtCore.QObject):
    """The wheel over the 3D view: our zoom, not VTK's (which only goes towards the middle and never past it)."""

    def __init__(self, win):
        super().__init__(win)
        self.win = win

    def eventFilter(self, obj, e):
        if e.type() == QtCore.QEvent.Wheel:
            self.win._wheel(e)
            return True
        return False


class _SpaceToSelect(QtCore.QObject):
    """SketchUp's #1 shortcut: Space switches immediately to Select from any tool/mode whenever focus is not in an
    active text input or editor (preserving empty-command-line / viewport / panel Space -> Select)."""

    def __init__(self, win):
        super().__init__(win)
        self.win = win

    def _widget_blocks_space(self, w) -> bool:
        if w is None or not isinstance(w, QtWidgets.QWidget):
            return False
        cmd_edit = getattr(getattr(self.win, "cmd_bar", None), "edit", None)
        if w is cmd_edit:
            return bool(w.text().strip())
        if isinstance(w, QtWidgets.QLineEdit):
            return not w.isReadOnly()
        if isinstance(w, (QtWidgets.QTextEdit, QtWidgets.QPlainTextEdit)):
            return not w.isReadOnly()
        if isinstance(w, QtWidgets.QAbstractSpinBox):
            return not w.isReadOnly()
        if isinstance(w, QtWidgets.QComboBox) and w.isEditable():
            return True
        return False

    def eventFilter(self, obj, e):
        t = e.type()
        if t not in (QtCore.QEvent.KeyPress, QtCore.QEvent.ShortcutOverride):
            return False
        if e.key() != Qt.Key_Space or e.modifiers() != Qt.NoModifier:
            return False
        if not isinstance(obj, QtWidgets.QWidget) or obj.window() is not self.win:
            return False
        if getattr(self.win, "is_presenting", False):
            return False
        fw = QtWidgets.QApplication.focusWidget()
        if self._widget_blocks_space(obj):
            return False
        if fw is not None and fw.window() is self.win and self._widget_blocks_space(fw):
            return False
        if t == QtCore.QEvent.ShortcutOverride:
            e.accept()
            return True
        if e.isAutoRepeat():
            return True
        self.win.set_mode("select")
        it = getattr(getattr(self.win, "plotter", None), "interactor", None)
        if it is not None:
            it.setFocus(Qt.ShortcutFocusReason)
        return True


class NavigationTools:
    """Mixed into MainWindow (see the module docstring)."""

    def _init_navigation(self):
        self._nav = None  # the camera drag in progress
        self._wheel_last = None  # the point the last wheel notch zoomed on
        self._nav_drawn = {}  # renderer -> its camera's modified time when the last frame was drawn
        self._nav_band = None
        self._nav_pacer = FramePacer(self, self.plotter.render, FRAME_RATES[graphics.current().level])
        self._wheel_smooth = SmoothWheelZoom(self)
        self._nav_anim = CameraAnimator(self)
        self._wheel_rest = QtCore.QTimer(self, singleShot=True, interval=WHEEL_REST_MS, timeout=self._wheel_rested)
        iren = self.plotter.iren.interactor
        for event in ("MouseMoveEvent", "LeftButtonPressEvent", "MiddleButtonPressEvent", "RightButtonPressEvent"):
            iren.AddObserver(event, self._wheel_stop_now, _FIRST)  # before anything looks at the parts
        self._nav_obs = {  # name -> observer tag (an observer stops an event by setting its own abort flag)
            "left": iren.AddObserver("LeftButtonPressEvent", self._nav_left_early, _EARLY),
            "left_late": iren.AddObserver("LeftButtonPressEvent", self._nav_left_late, _LATE),
            "middle": iren.AddObserver("MiddleButtonPressEvent", self._nav_middle, _EARLY),
            "right": iren.AddObserver("RightButtonPressEvent", self._nav_right, _EARLY),
            "move": iren.AddObserver("MouseMoveEvent", self._nav_move, _EARLY),
            "left_up_early": iren.AddObserver("LeftButtonReleaseEvent", self._nav_release_left_early, _EARLY),
            "left_up": iren.AddObserver("LeftButtonReleaseEvent", self._nav_release_left, _LATE),
            "MiddleButtonReleaseEvent": iren.AddObserver("MiddleButtonReleaseEvent", self._nav_release, _EARLY),
            "RightButtonReleaseEvent": iren.AddObserver("RightButtonReleaseEvent", self._nav_release, _EARLY),
        }
        self.plotter.ren_win.AddObserver("EndEvent", self._nav_frame_drawn)
        self._wheel_filter = _WheelToZoom(self)
        self.plotter.interactor.installEventFilter(self._wheel_filter)
        app = QtWidgets.QApplication.instance()
        if app is not None:
            self._space_filter = _SpaceToSelect(self)
            app.installEventFilter(self._space_filter)
        self._nav_actions()

    def _nav_actions(self):
        """Esc, Zoom Extents, Back edges, Select All / None and the View > Camera menu (the camera tools' own
        actions are made with the other tools in gui.py)."""
        def action(text, keys, slot, tip=""):
            act = QtGui.QAction(text, self, toolTip=tip or text)
            act.setShortcuts([QtGui.QKeySequence(k) for k in keys])
            act.triggered.connect(lambda *_: slot())
            self.addAction(act)
            return act

        self.escape_act = action("Cancel", ["Esc"], self.escape_pressed,
                                 "Esc: stop what the tool is doing (again: back to Select)")
        self.zoom_extents_act = action("Zoom Extents", ["Shift+Z", "Ctrl+Shift+E", "Home"],
                                       lambda: self.reset_view(animate=True),
                                       "Zoom Extents (Shift+Z): fit everything in the view")
        self.back_edges_act = action("Back Edges", ["K"], self.toggle_back_edges,
                                     "Back Edges (K): the edges behind the faces as dashed lines")
        self.back_edges_act.setCheckable(True)
        self.select_all_act = action("Select All", ["Ctrl+A"], self.select_all)
        self.select_none_act = action("Select None", ["Ctrl+T"], self.select_none)
        view = next((a.menu() for a in self.main_menu.actions()
                     if a.menu() is not None and a.menu().title().replace("&", "") == "View"), None)
        if view is not None:
            cam = QtWidgets.QMenu("Camera", view)
            for mode in CAMERA_MODES:
                cam.addAction(self.tool_actions[mode])
            cam.addAction(self.zoom_extents_act)
            first = view.actions()[0] if view.actions() else None
            view.insertMenu(first, cam)
            view.insertAction(first, self.back_edges_act)
            view.insertSeparator(first)
        edit = next((a.menu() for a in self.main_menu.actions()
                     if a.menu() is not None and a.menu().title().replace("&", "") == "Edit"), None)
        if edit is not None:
            edit.addSeparator()
            edit.addAction(self.select_all_act)
            edit.addAction(self.select_none_act)

    # ------------------------------------------------------------------ SketchUp's other keys
    def escape_pressed(self):
        """Esc, as in SketchUp: stop what the tool is in the middle of and stay in the tool. With nothing going on,
        back to Select; in Select, close the group or component being edited."""
        if self.is_presenting:
            return
        if getattr(self, "_photo_place", None) is not None:
            self.cancel_photo_place()
            return
        if hasattr(self, "_photo_grip_cancel_active_drag") and self._photo_grip_cancel_active_drag():
            return
        mode = self.click_mode
        if (self.command_running or getattr(self, "_placing", None) is not None
                or getattr(self, "_axes_pick", None) is not None or mode == "shape"):
            return self.set_mode("select")
        if mode != "select" and self._tool_busy():
            self.set_mode(mode)  # choosing the tool again drops what it was doing
            self.statusBar().showMessage("Cancelled · Esc again goes back to Select")
            return
        if mode == "select" and self._tool_busy():
            self.set_mode("select")
            self.statusBar().showMessage("Cancelled")
            return
        if mode == "select" and getattr(self, "edit_path", None):
            self.close_group()
            self.tool_actions["select"].setChecked(True)
            return
        self.set_mode("select")

    def _tool_busy(self) -> bool:
        """Is the tool in the middle of something (points clicked, a drag held)?"""
        return bool(getattr(self, "_draw_pts", None) or getattr(self, "_tape_start", None) is not None
                    or getattr(self, "_face_draw", None) is not None
                    or getattr(self, "_circle_center", None) is not None or getattr(self, "_drag", None) is not None
                    or getattr(self, "_su_state", None) is not None or getattr(self, "_cut", None) is not None
                    or getattr(self, "_room_first", None) is not None  # a room's first corner (ui/roomtool.py)
                    or getattr(self, "_grip", None) is not None  # a Scale grip's stretch (ui/scalegrips.py)
                    or getattr(self, "_photo_place", None) is not None  # 2-click photo placement (ui/photo_grips.py)
                    or (hasattr(self, "_roof_busy") and self._roof_busy()))  # a roof being edited (ui/rooftools.py)

    def select_all(self):
        self._select_everything()
        self.statusBar().showMessage("Selected everything shown (Ctrl+T selects nothing)")

    def select_none(self):
        self._set_selection(set(), set())
        self.statusBar().showMessage("Nothing selected")

    def _nav_mode_changed(self, mode):
        """set_mode calls this: the camera tools show their own mouse pointer."""
        it = self.plotter.interactor
        if mode in CAMERA_CURSORS:
            it.setCursor(CAMERA_CURSORS[mode])
        elif it.cursor().shape() in CAMERA_CURSORS.values() or it.cursor().shape() == Qt.ClosedHandCursor:
            it.unsetCursor()

    # ------------------------------------------------------------------ what is under the mouse
    def _nav_frame_drawn(self, *_):
        for v in self.order:
            self._nav_drawn[_addr(v.renderer)] = v.renderer.GetActiveCamera().GetMTime()

    def _nav_scene_size(self, ren) -> float:
        b = ren.ComputeVisiblePropBounds()
        if b[0] > b[1]:
            return 10.0
        return float(np.linalg.norm([b[1] - b[0], b[3] - b[2], b[5] - b[4]])) or 10.0

    def _nav_floor(self, ren) -> float:
        """The smallest zoom distance: zoom steps never get shorter than a fifth of it, so a face is passed."""
        return min(max(0.001 * self._nav_scene_size(ren), 0.05), 1.0)

    def _nav_point(self, ren, x, y):
        """The world point under display point (x, y): the drawn surface or scan point there (from the depth of the
        last frame), else the ground ahead, else a point straight ahead at the usual distance."""
        cam = ren.GetActiveCamera()
        if self._nav_drawn.get(_addr(ren)) != cam.GetMTime():  # the last frame is of another camera: draw one
            self.plotter.ren_win.Render()
        z = ren.GetZ(int(x), int(y))
        if z < 1.0 - 1e-6:
            ren.SetDisplayPoint(float(x), float(y), z)
            ren.DisplayToWorld()
            w = ren.GetWorldPoint()
            if abs(w[3]) > 1e-12:
                return np.array(w[:3], float) / w[3]
        pts = []
        for depth in (0.0, 1.0):
            ren.SetDisplayPoint(float(x), float(y), depth)
            ren.DisplayToWorld()
            w = ren.GetWorldPoint()
            pts.append(np.array(w[:3], float) / (w[3] or 1.0))
        o, u = pts[0], _unit(pts[1] - pts[0])
        c, f, dop, _r, _u = _frame(cam)
        if cam.GetParallelProjection():
            return o + u * float(np.dot(f - o, u))
        ref = max(float(cam.GetDistance()), 0.05 * self._nav_scene_size(ren))
        if abs(u[2]) > 1e-9:
            t = (float(self.project.ground_z()) - c[2]) / u[2]
            if 0 < t < 3.0 * ref:
                return c + t * u
        return c + u * ref

    def _nav_done(self, ren, ahead=None):
        """After a camera move: near and far clipping that fit (close to a face its parts must not be cut away),
        then draw."""
        cam = ren.GetActiveCamera()
        if (ren is self.main_view.renderer and getattr(self, "_two_point_active", False)
                and hasattr(self, "_supro_keep_two_point_level")):
            self._supro_keep_two_point_level(cam)
        if ahead is not None and not cam.GetParallelProjection():
            ren.SetNearClippingPlaneTolerance(0.0)  # VTK's own choice first
            ren.ResetCameraClippingRange()
            near, far = cam.GetClippingRange()
            want = 0.5 * max(float(ahead), 1e-3)
            if want < near and far > 0:
                ren.SetNearClippingPlaneTolerance(min(max(want / far, 1e-5), 0.001))
        ren.ResetCameraClippingRange()
        self._nav_pacer.request()

    def _qt_to_display(self, pos):
        it = self.plotter.interactor
        get_ratio = getattr(it, "_getPixelRatio", None)
        scale = get_ratio() if get_ratio is not None else it.devicePixelRatioF()
        return int(round(pos.x() * scale)), int(round((it.height() - pos.y() - 1) * scale))

    # ------------------------------------------------------------------ the wheel
    def _wheel(self, e):
        notches = e.angleDelta().y() / 120.0
        if not notches:
            return
        anim = getattr(self, "_nav_anim", None)
        if anim is not None and anim.is_active():
            anim.cancel()
        x, y = self._qt_to_display(e.position())
        # Discrete mouse wheels glide smoothly; precision trackpads (pixelDelta) zoom 1:1 immediately
        if (e.pixelDelta().isNull() and motion.enabled() and graphics.current().level != "low"
                and getattr(self, "_wheel_smooth", None) is not None):
            self._wheel_smooth.push(x, y, notches)
            return
        self.zoom_at(x, y, notches)

    def zoom_at(self, x, y, notches: float):
        """Zoom the view under display point (x, y) towards what is there (notches > 0) or away (< 0)."""
        anim = getattr(self, "_nav_anim", None)
        if anim is not None and anim.is_active():
            anim.cancel()
        ren = self._renderer_at(x, y)
        cam = ren.GetActiveCamera()
        floor = self._nav_floor(ren)
        last, now = self._wheel_last, time.monotonic()
        same = (last is not None and last["ren"] == _addr(ren) and abs(last["x"] - x) + abs(last["y"] - y) <= REUSE_PX
                and now - last["t"] < REUSE_SECONDS and last["mtime"] == cam.GetMTime()
                and (notches < 0 or last["ahead"] > floor))
        target = last["point"] if same else self._nav_point(ren, x, y)
        self._wheel_rest.start()  # merged parts and slower glass while the wheel turns (_camera_moving)
        self._camera_moving(True)  # light while the wheel turns; full detail a moment after the last notch
        self._camera_moving(False)
        ahead = zoom_camera(cam, target, notches, floor)
        self._nav_done(ren, max(ahead, floor))
        self._wheel_last = {"ren": _addr(ren), "x": x, "y": y, "t": now, "point": target, "ahead": ahead,
                            "mtime": cam.GetMTime()}

    # ------------------------------------------------------------------ dragging the camera
    def _nav_begin(self, kind, obj, button):
        if getattr(self, "_wheel_smooth", None) is not None:
            self._wheel_smooth.stop()
        if getattr(self, "_nav_anim", None) is not None:
            self._nav_anim.cancel()
        x, y = obj.GetEventPosition()
        ren = self._renderer_at(x, y)
        view = self._view_at(x, y)
        if kind == "orbit" and view is not self.main_view and view.kind != "3D":
            kind = "pan"  # a plan or elevation keeps its direction
        cam = ren.GetActiveCamera()
        pivot = self._nav_point(ren, x, y)
        c, _f, dop, _r, _u = _frame(cam)
        w, h = ren.GetSize()
        self._nav = {"kind": kind, "button": button, "ren": ren, "pivot": pivot, "start": (x, y), "last": (x, y),
                     "depth": max(float(np.dot(pivot - c, dop)), 1e-3), "size": (w, h)}
        if kind != "zoomwin":
            self._camera_moving(True)  # huge scans and models go light while the camera moves (ui/lod.py)
        it = self.plotter.interactor
        if kind == "pan":
            self._nav["cursor"] = it.cursor().shape()
            it.setCursor(Qt.ClosedHandCursor)
        elif kind == "zoomwin":
            if self._nav_band is None:
                self._nav_band = QtWidgets.QRubberBand(QtWidgets.QRubberBand.Rectangle, it)
            self._nav_band.setGeometry(QtCore.QRect(self._display_to_qt(x, y), QtCore.QSize(1, 1)))
            self._nav_band.show()

    def _display_to_qt(self, x, y):
        it = self.plotter.interactor
        get_ratio = getattr(it, "_getPixelRatio", None)
        scale = (get_ratio() if get_ratio is not None else it.devicePixelRatioF()) or 1.0
        return QtCore.QPoint(int(round(x / scale)), int(round(it.height() - 1 - y / scale)))

    def _abort_nav(self, name):
        """Stop the event from going on to the observers after ours (the tools, the old camera control)."""
        self.plotter.iren.interactor.GetCommand(self._nav_obs[name]).SetAbortFlag(1)

    def _nav_set_pan_cursor(self, nav, on: bool):
        it = self.plotter.interactor
        if on:
            if "cursor" not in nav:
                nav["cursor"] = it.cursor().shape()
            if it.cursor().shape() != Qt.ClosedHandCursor:
                it.setCursor(Qt.ClosedHandCursor)
        elif "cursor" in nav:
            prev = nav.pop("cursor")
            it.setCursor(prev) if prev != Qt.ArrowCursor else it.unsetCursor()

    def _nav_is_panning(self, nav, obj) -> bool:
        if nav["kind"] == "pan":
            return True
        if nav["kind"] != "orbit":
            return False
        if bool(getattr(obj, "GetShiftKey", lambda: 0)()):
            return True
        if nav.get("chord_left") or nav.get("chord_middle"):
            return True
        if nav["button"] == "middle" and bool(QtWidgets.QApplication.mouseButtons() & Qt.LeftButton):
            return True
        return False

    def _nav_free_orbit_held(self, obj) -> bool:
        """SketchUp Windows uses Ctrl to suspend gravity during Orbit; Alt is also supported."""
        if bool(getattr(obj, "GetControlKey", lambda: 0)()) or bool(getattr(obj, "GetAltKey", lambda: 0)()):
            return True
        return bool(QtWidgets.QApplication.keyboardModifiers() & (Qt.ControlModifier | Qt.AltModifier))

    def _nav_left_early(self, obj, _event):
        """The camera tools take the left button before any other tool; LMB during MMB orbit engages chord Pan."""
        if self._nav is not None and self._nav["button"] == "middle" and self._nav["kind"] in ("orbit", "pan"):
            self._nav["chord_left"] = True
            self._nav_set_pan_cursor(self._nav, True)
            self._abort_nav("left")
            return
        if self.click_mode in CAMERA_MODES and not self.is_presenting:
            kind = self.click_mode
            if kind == "zoom" and obj.GetShiftKey():  # SketchUp: Shift + drag in Zoom changes the field of view
                kind = "fov"
            self._nav_begin(kind, obj, "left")
            if kind == "orbit" and obj.GetShiftKey():
                self._nav_set_pan_cursor(self._nav, True)
            self._abort_nav("left")

    def _nav_left_late(self, obj, _event):
        """A left press that no tool took: orbit (Shift: pan), as before, but with the level-horizon orbit."""
        if self._nav is None:
            self._nav_begin("orbit", obj, "left")
            if obj.GetShiftKey():
                self._nav_set_pan_cursor(self._nav, True)
        self._abort_nav("left_late")

    def _nav_middle(self, obj, _event):
        if self._nav is not None and self._nav["button"] == "left" and self._nav["kind"] == "orbit":
            self._nav["chord_middle"] = True
            self._nav_set_pan_cursor(self._nav, True)
            self._abort_nav("middle")
            return
        x, y = obj.GetEventPosition()
        if obj.GetRepeatCount():  # a double click with the middle button: centre the view there
            ren = self._renderer_at(x, y)
            cam = ren.GetActiveCamera()
            before = camera_state(cam)
            if centre_camera(cam, self._nav_point(ren, x, y)):
                if (ren is self.main_view.renderer and getattr(self, "_two_point_active", False)
                        and hasattr(self, "_supro_keep_two_point_level")):
                    self._supro_keep_two_point_level(cam)
                after = camera_state(cam)
                anim = getattr(self, "_nav_anim", None)
                if anim is not None and motion.enabled() and graphics.current().level != "low":
                    interpolate_camera(cam, before, before, 0.0, ease=False)
                    anim.animate_to(ren, after)
                else:
                    self._nav_done(ren)
        else:
            self._nav_begin("orbit", obj, "middle")
            if obj.GetShiftKey() or bool(QtWidgets.QApplication.mouseButtons() & Qt.LeftButton):
                self._nav_set_pan_cursor(self._nav, True)
        self._abort_nav("middle")

    def _nav_right(self, obj, _event):
        """Right-drag moves the view right, left, up and down (a pan: what you press on follows the mouse)."""
        self._nav_begin("pan", obj, "right")
        self._abort_nav("right")

    def _nav_move(self, obj, _event):
        nav = self._nav
        if nav is None:
            return
        x, y = obj.GetEventPosition()
        lx, ly = nav["last"]
        dx, dy = x - lx, y - ly
        nav["last"] = (x, y)
        ren, cam = nav["ren"], nav["ren"].GetActiveCamera()
        w, h = nav["size"]
        kind = nav["kind"]
        if kind == "orbit":
            panning = self._nav_is_panning(nav, obj)
            self._nav_set_pan_cursor(nav, panning)
            if panning and (dx or dy):  # Shift mid-drag (LMB or MMB) or MMB+LMB chord: Pan
                pan_camera(cam, dx, dy, nav["depth"], (w, h))
                self._nav_done(ren)
            elif dx or dy:
                if ren is self.main_view.renderer and getattr(self, "_two_point_active", False):
                    self.set_two_point_perspective(False)
                turn = free_orbit_camera if self._nav_free_orbit_held(obj) else orbit_camera
                turn(cam, nav["pivot"], -dx * ORBIT_DEGREES / max(w, 1), -dy * ORBIT_DEGREES / max(h, 1))
                self._nav_done(ren)
        elif kind == "fov" and dy:
            self._nav_fov(cam, dy)
            self._nav_done(ren)
        elif kind == "pan" and (dx or dy):
            pan_camera(cam, dx, dy, nav["depth"], (w, h))
            self._nav_done(ren)
        elif kind == "zoom" and dy:
            floor = self._nav_floor(ren)
            ahead = zoom_camera(cam, nav["pivot"], dy / DRAG_ZOOM_PX, floor)
            self._nav_done(ren, max(ahead, floor))
        elif kind == "zoomwin" and self._nav_band is not None:
            self._nav_band.setGeometry(QtCore.QRect(self._display_to_qt(*nav["start"]),
                                                    self._display_to_qt(x, y)).normalized())
        self._abort_nav("move")

    def _nav_release_left_early(self, obj, _event):
        if self._nav is not None and self._nav.get("chord_left"):
            self._nav["chord_left"] = False
            if not self._nav_is_panning(self._nav, obj):
                self._nav_set_pan_cursor(self._nav, False)
            self._abort_nav("left_up_early")

    def _nav_release_left(self, obj, _event):
        if self._nav is not None and self._nav["button"] == "left":
            self._nav_end(obj)

    def _nav_release(self, obj, event):
        if event == "MiddleButtonReleaseEvent" and self._nav is not None and self._nav.get("chord_middle"):
            self._nav["chord_middle"] = False
            if not self._nav_is_panning(self._nav, obj):
                self._nav_set_pan_cursor(self._nav, False)
            self._abort_nav(event)
            return
        if self._nav is not None and self._nav["button"] != "left":
            self._nav_end(obj)
        self._abort_nav(event)

    def _animate_main_camera(self, apply_target, *, animate: bool = True, ms: int = TRANSITION_MS) -> None:
        """Compute a target camera pose via *apply_target* and glide smoothly to it (OutCubic, interruptible).

        Falls back to an instant jump when *animate* is False, motion is disabled, graphics quality is Low,
        or the projection mode (perspective <-> parallel) changes.
        """
        ren = self.main_view.renderer
        cam = ren.GetActiveCamera()
        anim = getattr(self, "_nav_anim", None)
        if anim is not None:
            anim.cancel()
        want_glide = (
            bool(animate)
            and anim is not None
            and motion.enabled()
            and ms > 0
            and graphics.current().level != "low"
        )
        if not want_glide:
            apply_target()
            self.plotter.render()
            return
        start = camera_state(cam)
        apply_target()
        end = camera_state(cam)
        if bool(start["parallel"]) != bool(end["parallel"]):
            self.plotter.render()
            return
        if (
            np.allclose(start["pos"], end["pos"], atol=1e-6)
            and np.allclose(start["focal"], end["focal"], atol=1e-6)
            and np.allclose(start["up"], end["up"], atol=1e-6)
            and abs(float(start["scale"]) - float(end["scale"])) <= 1e-6
        ):
            self.plotter.render()
            return
        interpolate_camera(cam, start, start, 0.0, ease=False)
        anim.animate_to(ren, end, ms=ms)

    def _camera_moving(self, on: bool):
        lod = getattr(self, "lod", None)
        if lod is not None:
            lod.moving() if on else lod.stopped()
        self._view_moving()

    def _view_moving(self):
        """While the camera is dragged (orbit, pan, zoom, Walk, Look) or the wheel turns, many small parts are drawn
        merged (ui/batch.py) and the glass panels follow the view 10 times a second (ui/glass.py)."""
        anim = getattr(self, "_nav_anim", None)
        moving = (self._nav is not None or getattr(self, "_walk", None) is not None
                  or self._wheel_rest.isActive() or (anim is not None and anim.is_active()))
        batch = getattr(self, "batch", None)
        if batch is not None:
            batch.moving(self.model_actors) if moving else batch.stopped()
        glass = getattr(self, "glass", None)
        if glass is not None:
            glass.camera_moving(moving)

    def _wheel_rested(self):
        self._view_moving()

    def _wheel_stop_now(self, *_):
        """The mouse moves or a button goes down: the wheel has rested, so snapping, picking and clicks see the real
        parts (the merged copy can't be picked)."""
        if getattr(self, "_wheel_smooth", None) is not None:
            self._wheel_smooth.stop()
        if self._wheel_rest.isActive():
            self._wheel_rest.stop()
            self._view_moving()

    def _nav_end(self, obj):
        nav, self._nav = self._nav, None
        if nav["kind"] != "zoomwin":
            self._camera_moving(False)
            self._nav_pacer.flush()
        if "cursor" in nav:
            self._nav_set_pan_cursor(nav, False)
        if nav["kind"] != "zoomwin":
            return
        if self._nav_band is not None:
            self._nav_band.hide()
        x, y = obj.GetEventPosition()
        (sx, sy), (w, h) = nav["start"], nav["size"]
        bw, bh = abs(x - sx), abs(y - sy)
        if bw < 6 and bh < 6:  # a click: nothing to zoom to
            return
        ren = nav["ren"]
        point = self._nav_point(ren, (x + sx) / 2.0, (y + sy) / 2.0)
        cam = ren.GetActiveCamera()
        before = camera_state(cam)
        if zoom_window_camera(cam, point, max(bw / max(w, 1), bh / max(h, 1))):
            if (ren is self.main_view.renderer and getattr(self, "_two_point_active", False)
                    and hasattr(self, "_supro_keep_two_point_level")):
                self._supro_keep_two_point_level(cam)
            after = camera_state(cam)
            ahead = float(np.linalg.norm(point - after["pos"]))
            anim = getattr(self, "_nav_anim", None)
            if anim is not None and motion.enabled() and graphics.current().level != "low":
                interpolate_camera(cam, before, before, 0.0, ease=False)
                anim.animate_to(ren, after, ahead=ahead)
            else:
                self._nav_done(ren, ahead)
