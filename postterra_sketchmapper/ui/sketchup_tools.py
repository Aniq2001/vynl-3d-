"""More SketchUp tools (a mixin like SketchUpExtras): Follow Me, 3D Text, Position Camera, Walk, Look Around,
Protractor and Rotated Rectangle.

* **Follow Me** (☰ Tools > Follow Me): pick a profile, then click a building. A *cornice*, *eaves*, *gutter* or
  *parapet* runs all the way round under (or on) its roof edge, a *plinth* round its foot, a *band* or *round
  moulding* round it at the height clicked on a wall (Shift+click puts any profile at the clicked height); courtyards
  get it too. The *lathe* profiles (dome, onion dome, spire, column, drum, finial) spin round where you click: on a
  roof a dome grows to fit the roof (Shift+click: the middle of the roof). Then type a size: a factor like ``1.5``
  for a moulding, the radius (``3``) or radius and height (``3,5``) for a dome. Tab picks the next profile.
  *Your own shape and path*: click a face, then the path's points (ui/followme_own.py).
* **3D Text** (☰ Tools > 3D Text…): type the text, choose font, height and depth (or flat), then click a wall (the
  letters stand on it, reading along it), a roof or the ground (they lie on it, reading across the screen).
* **Position Camera** (View > Camera): click where to stand: your eye goes 1.68 m (SketchUp's 5' 6") above that
  floor, looking the way the view looked; type another eye height. Then you are in **Look Around**: drag to turn
  your head. **Walk**: hold the left button and move the mouse up to walk forward, down back, left and right to
  turn (the further, the faster); Ctrl runs, Shift moves up and down and sideways. The arrow keys step and turn.
  Walls of buildings stop you (Alt walks through).
* **Protractor** (☰ Tools): click the centre, click a point on the base line (or just type an angle: the base line
  is then the red axis), then click or type the angle (``30``, ``-45`` or a slope like ``1:2``): a guide line at that
  angle (the drawing tools snap to it; Edit > Delete Guides removes it). It turns in 15° steps while snapping is on.
* **Rotated Rectangle** (☰ Tools): click two corners for one side at any angle (or type its length), then click or
  type the width: a flat face, or a building when New height is set.
"""
from __future__ import annotations

import math

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import sketchup_shapes as ss
from .. import stretch
from .followme_own import OWN, OWN_LABEL, FollowMeOwn
from .protractor_gizmo import plane_basis, ray_plane_intersect, rotate_in_plane, signed_angle_in_plane
from .sandbox_tools import SANDBOX_HINTS, SANDBOX_INSTRUCTOR, SANDBOX_LABELS, SandboxTools

EYE_HEIGHT = 1.676  # m: SketchUp's 5' 6"
CLICK_TOOLS = ("followme", "text3d", "protractor", "rrect", "axes3d", "poscam", "sbscratch", "stamp",
               "adddetail", "flipedge")
DRAG_CAMERA_TOOLS = ("walk", "look")
TOOL_LABELS = {"followme": "Follow Me", "text3d": "3D Text", "protractor": "Protractor", "rrect": "Rotated Rectangle",
               "axes3d": "Axes (3D)", "poscam": "Position Camera", "walk": "Walk", "look": "Look Around"}
TOOL_HINTS = {
    "followme": "Follow Me: click a building (a moulding runs round it) or a roof / the ground (a dome spins there) "
                "· Tab: next profile · Shift: at the clicked height / roof middle · then type a size",
    "text3d": "3D Text: click a wall, roof or the ground to place the letters · Esc cancels",
    "protractor": "Protractor: click the centre, then a point on the base line (or type an angle), then the angle",
    "rrect": "Rotated Rectangle: click two corners for one side at any angle, then click or type the width",
    "axes3d": "3D Axes (1/3): click the new origin on the ground or any 3D face/vertex, then Red (X), then Green (Y)",
    "poscam": "Position Camera: click where to stand (eye 1.68 m above the floor) · then type another eye height",
    "walk": "Walk: hold the left button, move up to walk, down to go back, sideways to turn · Ctrl runs · Shift: up / "
            "down and sideways · arrows step · type an eye height",
    "look": "Look Around: drag to turn your head · type an eye height · Walk (View > Camera) to move",
}
INSTRUCTOR_TEXTS = {
    "followme": ("Run a profile round a building or spin it round a point (SketchUp's Follow Me).",
                 ["Pick a profile in ☰ Tools > Follow Me (or press Tab).",
                  "Your own shape and path: click the face that is the shape, click the path's points and press Enter; "
                  "or Alt+click a face to go round its edge.",
                  "Click a building: cornice, eaves, gutter and parapet go round its roof edge, a plinth round its "
                  "foot, a band at the height you click on a wall.",
                  "For a dome, spire or column, click a roof or the ground.", "Type a size to change the last one."],
                 ["Tab: next profile", "Shift: at the clicked height (dome: the middle of the roof)"]),
    "text3d": ("Letters as a 3D model (SketchUp's 3D Text).",
               ["Type the text and choose the font, height and depth.",
                "Click a wall to stand the letters on it, or a roof or the ground to lay them on it."],
               ["Esc: cancel"]),
    "protractor": ("Guide lines at an angle (SketchUp's Protractor).",
                   ["Click the centre.", "Click a point on the base line (or type an angle now: red is the base).",
                    "Click or type the angle: 30, -45 or a slope like 1:2."],
                   ["Snapping on: 15° steps", "Esc: cancel"]),
    "rrect": ("A rectangle at any angle, made into a building (SketchUp's Rotated Rectangle).",
              ["Click the first corner.", "Click (or type the length of) the first side.",
               "Click or type the width."], ["Esc: cancel"]),
    "axes3d": ("Place custom 3D RGB drawing axes on any sloped roof, angled wing, or ground point.",
               ["Click 1: place the new origin (snaps to 3D faces, vertices, or ground).",
                "Click 2: set the Red (X) direction in 3D.",
                "Click 3: set the Green (Y) direction — Blue (Z) derives automatically."],
               ["Right-click > Axes > Align View or Reset Axes", "Esc: cancel"]),
    "poscam": ("Stand somewhere in the model (SketchUp's Position Camera).",
               ["Click a floor, roof or the ground: your eye goes 1.68 m above it.", "Type another eye height."],
               ["Then drag to look around, or use Walk"]),
    "walk": ("Walk through the model (SketchUp's Walk).",
             ["Hold the left button: up walks forward, down back, sideways turns.", "Let go to stop."],
             ["Ctrl: run", "Shift: up / down and sideways", "Alt: through walls", "Arrows: step and turn"]),
    "look": ("Turn your head where you stand (SketchUp's Look Around).", ["Drag to look around."],
             ["Type an eye height"]),
}
TOOL_LABELS.update(SANDBOX_LABELS)
TOOL_HINTS.update({k: v.format(spacing=1.0, radius=5.0, offset=2.0) for k, v in SANDBOX_HINTS.items()})
INSTRUCTOR_TEXTS.update(SANDBOX_INSTRUCTOR)
SCALE_GRIP = 0.3  # a press this share of the box from a corner of the selection scales about the opposite corner
SWEEP_COLOUR = (236, 231, 220)
LATHE_COLOURS = {"dome": (205, 168, 84), "onion": (205, 168, 84), "finial": (205, 168, 84), "spire": (92, 100, 112),
                 "column": (238, 234, 226), "drum": (226, 220, 206)}
LATHE_RADIUS = {"dome": 3.0, "onion": 2.0, "spire": 1.5, "column": 0.25, "drum": 3.0, "finial": 0.3}
FIT_TO_ROOF = ("dome", "onion", "spire", "drum")
TEXT_DEFAULTS = {"text": "PostTerra", "family": "Arial", "bold": True, "italic": False, "align": "left",
                 "height": 0.25, "depth": 0.05, "colour": (44, 48, 56)}  # IngeTrazo's: bold, 25 cm high, 5 cm deep
WALK_SPEED = 0.04  # m/s for each pixel the mouse is above (or below) where it was pressed
TURN_SPEED = 0.5  # degrees/s for each pixel to the side
LOOK_DEGREES = 0.25  # degrees per pixel dragged in Look Around
DEAD_PX = 4


# ---------------------------------------------------------------------------------------------- pure helpers
def look_around(pos, focal, yaw_deg: float, pitch_deg: float, max_pitch: float = 85.0) -> np.ndarray:
    """The new focal point when the eye at *pos* turns *yaw_deg* to the left (counter-clockwise seen from above) and
    looks *pitch_deg* up; it never tips over (at most *max_pitch* up or down)."""
    pos = np.asarray(pos, float)
    d = np.asarray(focal, float) - pos
    dist = max(float(np.linalg.norm(d)), 1e-6)
    d = d / dist
    yaw = math.atan2(d[1], d[0]) + math.radians(yaw_deg)
    lim = math.radians(max_pitch)
    pitch = min(max(math.asin(min(max(d[2], -1.0), 1.0)) + math.radians(pitch_deg), -lim), lim)
    nd = np.array([math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch)])
    return pos + nd * dist


def walk_camera(pos, focal, forward: float = 0.0, right: float = 0.0, up: float = 0.0, yaw_deg: float = 0.0):
    """(pos, focal) after a step *forward* along the level direction the eye looks, *right* sideways and *up*, then a
    turn of *yaw_deg* to the left."""
    pos, focal = np.asarray(pos, float), np.asarray(focal, float)
    h = (focal - pos)[:2]
    if np.linalg.norm(h) < 1e-9:
        h = np.array([0.0, 1.0])
    h = h / np.linalg.norm(h)
    r = np.array([h[1], -h[0]])
    step = np.array([*(h * forward + r * right), up])
    pos, focal = pos + step, focal + step
    if yaw_deg:
        focal = look_around(pos, focal, yaw_deg, 0.0)
    return pos, focal


def parse_angle(text: str):
    """Degrees from typed text: ``30``, ``-45°``, ``12.5`` or a slope ``rise:run`` (``1:2``); None if it is not one."""
    t = str(text or "").strip().replace("°", "").replace("deg", "").strip()
    if not t:
        return None
    try:
        if ":" in t:
            rise, run = (float(v) for v in t.split(":", 1))
            if not run and not rise:
                return None
            return math.degrees(math.atan2(rise, run))
        return float(t)
    except ValueError:
        return None


def turn(u, degrees: float) -> np.ndarray:
    a = math.radians(degrees)
    c, s = math.cos(a), math.sin(a)
    u = np.asarray(u, float)[:2]
    return np.array([c * u[0] - s * u[1], s * u[0] + c * u[1]])


def signed_angle(u, v) -> float:
    """Degrees from plan direction *u* to *v* (counter-clockwise positive)."""
    u, v = np.asarray(u, float)[:2], np.asarray(v, float)[:2]
    return math.degrees(math.atan2(u[0] * v[1] - u[1] * v[0], float(u @ v)))


def rotated_rectangle(a, b, width: float):
    """The rectangle with side a -> b and *width* to its left (minus: to its right), as a shapely Polygon."""
    from shapely.geometry import Polygon

    a, b = np.asarray(a, float)[:2], np.asarray(b, float)[:2]
    d = b - a
    n = np.array([-d[1], d[0]]) / max(float(np.linalg.norm(d)), 1e-12)
    pts = [a, b, b + n * width, a + n * width]
    poly = Polygon(pts)
    return poly if poly.exterior.is_ccw else Polygon(pts[::-1])


def side_offset(a, b, p) -> float:
    """How far *p* is to the left of the line a -> b (minus: to the right)."""
    a, b, p = (np.asarray(v, float)[:2] for v in (a, b, p))
    d = b - a
    n = np.array([-d[1], d[0]]) / max(float(np.linalg.norm(d)), 1e-12)
    return float((p - a) @ n)


def text_axes(normal, screen_right):
    """(right, up) for letters on a face with *normal*: on a wall or slope they read along it, upright; on a level
    face (roof, ground) they lie flat, reading along the screen's right."""
    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    z = np.array([0.0, 0.0, 1.0])
    if abs(n[2]) < 0.9:
        up = z - n * float(z @ n)
        up /= np.linalg.norm(up)
        return np.cross(up, n), up
    r = np.asarray(screen_right, float).copy()
    r[2] = 0.0
    if np.linalg.norm(r) < 1e-9:
        r = np.array([1.0, 0.0, 0.0])
    r /= np.linalg.norm(r)
    if n[2] < 0:  # a ceiling: the letters face down
        r = -r
    up = np.cross(n, r)
    return r, up / np.linalg.norm(up)


def profile_icon(points, size: int = 28, colour="#3a5a8c") -> QtGui.QIcon:
    """A small picture of a profile's shape (for the Follow Me menu)."""
    pts = np.asarray(points, float)
    pm = QtGui.QPixmap(size, size)
    pm.fill(Qt.transparent)
    lo, hi = pts.min(0), pts.max(0)
    span = max(float(np.max(hi - lo)), 1e-9)
    k = (size - 6) / span
    off = (np.array([size, size]) - (hi - lo) * k) / 2.0
    poly = QtGui.QPolygonF([QtCore.QPointF(off[0] + (x - lo[0]) * k, size - off[1] - (y - lo[1]) * k)
                            for x, y in pts])
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    p.setPen(QtGui.QPen(QtGui.QColor(colour), 1.2))
    fill = QtGui.QColor(colour)
    fill.setAlpha(110)
    p.setBrush(fill)
    p.drawPolygon(poly)
    p.end()
    return QtGui.QIcon(pm)


def _lathe_outline(pts):
    """A lathe profile mirrored about its axis (the shape as seen from the side), for its icon."""
    pts = np.asarray(pts, float)
    return np.vstack([pts, pts[::-1] * (-1.0, 1.0)])


# ---------------------------------------------------------------------------------------------- 3D Text box
class Text3DDialog(QtWidgets.QDialog):
    """The 3D Text box, as IngeTrazo's: one line of text shown in the font chosen, Font, Bold, Italic, Height and
    Extruded (lengths: "0.25", "25cm", "10'"; Extruded 0 leaves flat letters). Align and colour are kept from before."""

    def __init__(self, parent, settings):
        super().__init__(parent)
        self.setWindowTitle("3D Text")
        s = dict(TEXT_DEFAULTS, **(settings or {}))
        self._kept = {"align": s.get("align", "left"), "colour": tuple(s["colour"])}
        self.colour = tuple(s["colour"])
        lay = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QFormLayout()
        self.text = QtWidgets.QLineEdit(" ".join(str(s["text"]).split()))
        self.text.setPlaceholderText("Enter text")
        form.addRow("Text", self.text)
        self.font_box = QtWidgets.QFontComboBox()
        self.font_box.setCurrentFont(QtGui.QFont(s["family"]))
        form.addRow("Font", self.font_box)
        row = QtWidgets.QHBoxLayout()
        self.bold = QtWidgets.QCheckBox("Bold", checked=bool(s["bold"]))
        self.italic = QtWidgets.QCheckBox("Italic", checked=bool(s["italic"]))
        row.addWidget(self.bold)
        row.addWidget(self.italic)
        row.addStretch(1)
        form.addRow("", row)
        self.height_box = QtWidgets.QLineEdit(f"{float(s['height']):g}")
        self.height_box.setToolTip("The letters' height: 0.25, 25cm, 10\" ...")
        form.addRow("Height", self.height_box)
        self.depth = QtWidgets.QLineEdit(f"{max(float(s['depth']), 0.0):g}")
        self.depth.setToolTip("0 leaves flat faces (no extrusion)")
        form.addRow("Extruded", self.depth)
        lay.addLayout(form)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Cancel)
        self.ok_button = place = buttons.addButton("Place", QtWidgets.QDialogButtonBox.AcceptRole)
        place.setDefault(True)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)
        for w in (self.text, self.height_box, self.depth):
            w.textChanged.connect(self._check)
        for w in (self.bold, self.italic):
            w.toggled.connect(self._check)
        self.font_box.currentFontChanged.connect(self._check)
        self._check()

    @staticmethod
    def _length(text):
        from .. import cad

        try:
            return float(cad.parse_length(str(text).strip()))
        except (cad.CadInputError, ValueError, TypeError):
            return None

    def _check(self, *_):
        f = QtGui.QFont(self.font_box.currentFont())
        f.setBold(self.bold.isChecked())
        f.setItalic(self.italic.isChecked())
        f.setPointSizeF(max(QtWidgets.QApplication.font().pointSizeF(), 8.0) * 1.4)
        self.text.setFont(f)  # the text shown in the font chosen, a bit larger
        h, d = self._length(self.height_box.text()), self._length(self.depth.text())
        ok_h, ok_d = h is not None and h >= 0.001, d is not None and d >= 0.0
        for w, ok in ((self.height_box, ok_h), (self.depth, ok_d)):
            w.setStyleSheet("" if ok else "color: #c0392b;")
        self.ok_button.setEnabled(ok_h and ok_d)

    def settings(self) -> dict:
        h, d = self._length(self.height_box.text()), self._length(self.depth.text())
        return {"text": self.text.text(), "family": self.font_box.currentFont().family(),
                "bold": self.bold.isChecked(), "italic": self.italic.isChecked(), "align": self._kept["align"],
                "height": max(h if h is not None else 0.25, 0.001), "depth": max(d if d is not None else 0.0, 0.0),
                "colour": self.colour}


class _WalkKeys(QtCore.QObject):
    """Arrow keys in Walk and Look Around: step forward / back and turn."""

    def __init__(self, win):
        super().__init__(win)
        self.win = win

    def eventFilter(self, obj, e):
        if e.type() == QtCore.QEvent.KeyPress and self.win.click_mode in DRAG_CAMERA_TOOLS:
            if e.key() in (Qt.Key_Up, Qt.Key_Down, Qt.Key_Left, Qt.Key_Right):
                self.win.walk_key(e.key(), bool(e.modifiers() & Qt.ControlModifier))
                return True
        if e.type() == QtCore.QEvent.KeyPress and self.win.click_mode == "followme" and e.key() == Qt.Key_Tab:
            self.win.next_followme_profile()
            return True
        if e.type() == QtCore.QEvent.KeyPress and self.win.click_mode in ("protractor", "rrect"):
            if hasattr(self.win, "_pg_arrow_key") and self.win._pg_arrow_key(e.key()):
                return True
        return False


# ---------------------------------------------------------------------------------------------- the mixin
class SketchUpTools(FollowMeOwn, SandboxTools):
    def _init_sketchup_tools(self):
        from .. import gui as _gui
        from . import tray as _tray

        _gui.STEP_HINTS.update(TOOL_HINTS)
        _tray.INSTRUCTOR.update({k: v for k, v in INSTRUCTOR_TEXTS.items() if k not in _tray.INSTRUCTOR})
        self.tool_labels = dict(getattr(self, "tool_labels", {}), **TOOL_LABELS)
        self.fm_profile = "cornice"
        self.fm_scale = 1.0
        self._fm_last = None
        self.t3d = dict(TEXT_DEFAULTS)
        self.eye_height = EYE_HEIGHT
        self._eye_floor = None
        self._su_state = None  # the Protractor's or Rotated Rectangle's clicks so far
        self._walk = None
        self._walk_timer = QtCore.QTimer(self, interval=30, timeout=self._walk_tick)
        self._walk_keys = _WalkKeys(self)
        self.plotter.interactor.installEventFilter(self._walk_keys)
        iren = self.plotter.iren.interactor
        self._walk_obs = {
            "press": iren.AddObserver("LeftButtonPressEvent", self._walk_press, 25.0),  # before the camera tools (20)
            "move": iren.AddObserver("MouseMoveEvent", self._walk_move, 25.0),
            "release": iren.AddObserver("LeftButtonReleaseEvent", self._walk_release, 25.0),
        }
        self._init_sandbox()
        self._su_tool_actions()

    def _su_tool_actions(self):
        group = self.tool_actions["select"].actionGroup()
        for mode, label in TOOL_LABELS.items():
            act = self.tool_actions.get(mode)
            if act is None:
                act = QtGui.QAction(label, self, checkable=True, toolTip=f"{label} · {TOOL_HINTS[mode]}")
                act.triggered.connect(lambda _=False, m=mode: self._tool_chosen(m))
                if group is not None:
                    group.addAction(act)
                self.tool_actions[mode] = act
            elif group is not None and act.actionGroup() is None:
                group.addAction(act)
        self.text3d_act = QtGui.QAction("3D Text…", self, toolTip="3D Text: letters as a 3D model, on a wall or lying "
                                                                  "on a roof or the ground")
        self.text3d_act.triggered.connect(lambda *_: self.open_3d_text())
        self.followme_menu = QtWidgets.QMenu("Follow Me", self)
        self.followme_menu.setToolTipsVisible(True)
        a = self.followme_menu.addAction(OWN_LABEL, lambda: self.followme_choose(OWN))
        a.setToolTip("Follow Me with any shape you drew: click its face, then click the path (or Alt+click a face to "
                     "go round its edge)")
        self.followme_menu.addSection("Round a building")
        for key, p in ss.SWEEP_PROFILES.items():
            a = self.followme_menu.addAction(profile_icon(p["pts"]), p["name"], lambda k=key: self.followme_choose(k))
            a.setToolTip(f"Follow Me with a {p['name'].lower()}: click a building")
        self.followme_menu.addSection("Spun round a point (lathe)")
        for key, p in ss.LATHE_PROFILES.items():
            a = self.followme_menu.addAction(profile_icon(_lathe_outline(p["pts"])), p["name"],
                                             lambda k=key: self.followme_choose(k))
            a.setToolTip(f"Follow Me round a circle: a {p['name'].lower()} where you click")
        self.align_view_act = QtGui.QAction("Align View", self, toolTip="Align the camera looking down the active "
                                            "drawing axes (-Z) with Green (+Y) screen-up")
        self.align_view_act.triggered.connect(lambda *_: self.align_view())
        self.reset_axes_act = QtGui.QAction("Reset Axes", self, toolTip="Restore the drawing axes to world X / Y / Z")
        self.reset_axes_act.triggered.connect(lambda *_: self.reset_axes())
        self.axes_menu = QtWidgets.QMenu("Axes", self)
        self.axes_menu.addAction(self.tool_actions["axes3d"])
        self.axes_menu.addAction(self.align_view_act)
        self.axes_menu.addAction(self.reset_axes_act)
        menus = {a.menu().title().replace("&", ""): a.menu() for a in self.main_menu.actions() if a.menu()}
        tools = menus.get("Tools")
        if tools is not None:
            first_sep = next((a for a in tools.actions() if a.isSeparator()), None)
            tools.insertSeparator(first_sep)
            tools.insertMenu(first_sep, self.followme_menu)
            self.sandbox_menu = self._sandbox_menu(tools)
            tools.insertMenu(first_sep, self.sandbox_menu)
            tools.insertMenu(first_sep, self.axes_menu)
            for a in (self.text3d_act, self.tool_actions["protractor"], self.tool_actions["rrect"]):
                tools.insertAction(first_sep, a)
        view = menus.get("View")
        cam = next((a.menu() for a in view.actions() if a.menu() is not None
                    and a.menu().title().replace("&", "") == "Camera"), None) if view is not None else None
        if cam is not None:
            cam.addSeparator()
            cam.addAction(self.align_view_act)
            for mode in ("poscam", "walk", "look"):
                cam.addAction(self.tool_actions[mode])

    # ---- hooks from gui.py
    def _su_tools_mode_changed(self, mode):
        """set_mode: the clicks a tool had made so far are dropped."""
        self._su_state = None
        if hasattr(self, "_pg_mode_changed"):
            self._pg_mode_changed(mode)
        if mode not in DRAG_CAMERA_TOOLS:
            self._walk_stop()
        if mode in ("poscam", "walk", "look"):
            self._eye_mode_started(mode)
        if mode in SANDBOX_LABELS:
            self._sandbox_hint(mode)
        self._sb_drag = None
        if hasattr(self, "_ext_tools_mode_changed"):  # Lasso, Dimension, Solid Tools ... (ui/extension_tools.py)
            self._ext_tools_mode_changed(mode)
        if hasattr(self, "_rect_axes_mode_changed"):  # Rectangle chips, Turn axes (ui/rectaxes.py)
            self._rect_axes_mode_changed(mode)

    def _su_tools_click(self, mode, x, y, ctrl=False) -> bool:
        done = self._ext_tools_click(mode, x, y) if hasattr(self, "_ext_tools_click") else None
        if done is not None:  # one of the Extensions tools (ui/extension_tools.py)
            return done
        if mode == "followme":
            return self._followme_click(x, y)
        if mode == "text3d":
            return self._text3d_click(x, y)
        if mode == "protractor":
            return self._protractor_click(x, y)
        if mode == "rrect":
            return self._rrect_click(x, y)
        if mode == "axes3d":
            return self._draw_axes_click(x, y)
        if mode == "poscam":
            return self._poscam_click(x, y)
        if mode == "sbscratch":
            return self._sbscratch_click(x, y)
        if mode == "stamp":
            return self._stamp_click(x, y)
        if mode == "adddetail":
            return self._adddetail_click(x, y)
        if mode == "flipedge":
            return self._flipedge_click(x, y)
        return False

    def _su_tools_move(self, x, y):
        if hasattr(self, "_rect_axes_move") and self._rect_axes_move(x, y):  # Turn axes, edge guides (ui/rectaxes.py)
            return
        if hasattr(self, "_ext_tools_move") and self._ext_tools_move(x, y):
            return
        if self.click_mode == "adddetail":
            return self._adddetail_move(x, y)
        if self.click_mode == "flipedge":
            return self._flipedge_move(x, y)
        st = self._su_state
        if st is None or st.get("mode") != self.click_mode:
            if self.click_mode in ("protractor", "rrect", "rotatebld") and hasattr(self, "_pg_hover_move"):
                self._pg_hover_move(x, y)
            return
        if st["mode"] == "followme":
            self._own_move(x, y)
        elif st["mode"] == "protractor":
            self._protractor_preview(x, y)
        elif st["mode"] == "rrect":
            self._rrect_preview(x, y)
        elif st["mode"] == "sbscratch":
            self._sbscratch_preview(x, y)

    def _su_typed(self, text) -> bool:
        """A value typed in the command line while one of these tools is on (then the guides' own typing)."""
        if hasattr(self, "_rect_axes_typed") and self._rect_axes_typed(text):  # AXES: an angle (ui/rectaxes.py)
            return True
        if hasattr(self, "_ext_typed") and self._ext_typed(text):  # Pipe radius, Round Corner ... (extension_tools)
            return True
        mode = self.click_mode
        if mode == "rotatebld" and getattr(self, "_fold_rot", None) is not None and self._fold_rot_typed(text):
            return True
        if mode == "followme" and self._followme_typed(text):
            return True
        if mode == "protractor" and self._su_state is not None and self._protractor_typed(text):
            return True
        if mode == "rrect" and self._su_state is not None and self._rrect_typed(text):
            return True
        if mode in ("poscam", "walk", "look") and self._eye_typed(text):
            return True
        if mode == "sbscratch" and self._sbscratch_typed(text):
            return True
        if mode == "smoove" and self._smoove_typed(text):
            return True
        if mode == "stamp" and self._stamp_typed(text):
            return True
        if mode == "adddetail" and self._adddetail_typed(text):
            return True
        if mode == "tape" and self._rescale_typed(text):  # SketchUp: type the real length after measuring
            return True
        return hasattr(self, "_guide_typed") and self._guide_typed(text)

    # ------------------------------------------------------------------ models made by these tools
    def _add_shape_model(self, name, V, F, colour, source):
        from ..loaders import MeshPart

        prj = self.project
        prj.checkpoint()
        part = MeshPart(vertices=np.asarray(V, float), faces=np.asarray(F, np.int64), color=tuple(colour), name=name)
        m = prj._add_geo_model(name, [part], source)
        self._after_model_change()
        self._set_selection(set(), {m.id})
        self.plotter.render()
        return m

    def _replace_shape_model(self, last, V, F) -> bool:
        """A typed size remakes the model the tool just made (the same undo step)."""
        from ..loaders import MeshPart

        prj = self.project
        m = prj.model(last["mid"])
        if m is None or len(prj._undo) != last["undo"]:
            return False
        prj.models.remove(m)
        part = MeshPart(vertices=np.asarray(V, float), faces=np.asarray(F, np.int64), color=m.parts[0].color,
                        name=m.parts[0].name)
        new = prj._add_geo_model(m.name, [part], m.source)
        new.layer = m.layer
        last["mid"] = new.id
        self._after_model_change()
        self._set_selection(set(), {new.id})
        self.plotter.render()
        return True

    # ------------------------------------------------------------------ Follow Me
    def followme_choose(self, key):
        """☰ Tools > Follow Me > a profile: the tool, with that profile."""
        if key != OWN and key not in ss.SWEEP_PROFILES and key not in ss.LATHE_PROFILES:
            raise KeyError(key)
        self._own_reset()
        self._fm_last = None  # a size typed now is for the new profile
        self.fm_profile = key
        self.fm_scale = 1.0
        if self.click_mode != "followme":
            self.set_mode("followme")
        self._followme_hint()

    def _followme_profile(self):
        key = self.fm_profile
        return ss.SWEEP_PROFILES.get(key) or ss.LATHE_PROFILES[key]

    def _followme_hint(self):
        key = self.fm_profile
        if key == OWN:
            return self._own_hint()
        name = self._followme_profile()["name"]
        if key in ss.SWEEP_PROFILES:
            self._hint(f"Follow Me · {name}: click a building · Shift+click a wall: at that height · Tab: next "
                       "profile · then type a size like 1.5")
        else:
            self._hint(f"Follow Me · {name}: click a roof or the ground · Shift+click a roof: its middle · Tab: next "
                       "profile · then type the radius (or radius,height)")

    def next_followme_profile(self):
        if self.fm_profile == OWN and self._own_tab():
            return
        keys = [*ss.SWEEP_PROFILES, *ss.LATHE_PROFILES, OWN]
        self.followme_choose(keys[(keys.index(self.fm_profile) + 1) % len(keys)])

    def _shift(self) -> bool:
        return bool(self.plotter.iren.interactor.GetShiftKey())

    def _followme_click(self, x, y) -> bool:
        key = self.fm_profile
        if key == OWN:
            return self._own_click(x, y)
        hit = None if self._in_plan(x, y) else self._model_hit(x, y)
        if key in ss.LATHE_PROFILES:
            return self._lathe_click(hit, x, y)
        if hit is None or hit.get("bid") is None:
            self._hint("Follow Me: click a building (its wall or roof) to run the profile round it")
            return False
        return self.followme_round(hit["bid"], key, at=hit["pos"] if self._shift() else None,
                                   wall=abs(float(hit["normal"][2])) < 0.5, clicked_z=float(hit["pos"][2]))

    def _sweep_height(self, b, key, at=None, wall=True, clicked_z=None) -> float:
        prof = ss.SWEEP_PROFILES[key]
        if at is not None:
            return float(at[2])
        if prof["at"] == "top":
            return float(b.roof_z)
        if prof["at"] == "foot":
            return float(b.base_z)
        top = max(t for _s, t in prof["pts"]) * self.fm_scale
        if wall and clicked_z is not None:
            return min(max(clicked_z, float(b.base_z) + top), float(b.roof_z) - top)
        return float(b.roof_z) - top

    def followme_round(self, bid, key=None, at=None, wall=True, clicked_z=None, scale=None):
        """Follow Me round building *bid*: the profile all the way round its footprint (one undo step)."""
        key = key or self.fm_profile
        b = self.project.building(bid)
        if b is None:
            return None
        scale = float(self.fm_scale if scale is None else scale)
        z = self._sweep_height(b, key, at, wall, clicked_z)
        prof = ss.SWEEP_PROFILES[key]
        V, F = ss.sweep_footprint(b.polygon, z, prof["pts"], scale)
        if not len(F):
            self._hint("This building's outline is too small for Follow Me")
            return None
        m = self._add_shape_model(f"{prof['name']} round {b.name or f'building #{b.id}'}", V, F, SWEEP_COLOUR,
                                  f"followme:{key}")
        self._fm_last = {"kind": "sweep", "mid": m.id, "undo": len(self.project._undo), "bid": bid, "key": key,
                         "z": z, "at": prof["at"] if at is None else "here"}
        self.statusBar().showMessage(f"Follow Me: {prof['name'].lower()} round {b.name or f'building #{b.id}'} at "
                                     f"{z:.2f} m · type a size (like 1.5) to change it · Ctrl+Z takes it away")
        return m

    def _lathe_click(self, hit, x, y) -> bool:
        key = self.fm_profile
        if hit is not None:
            pos, n, bid = np.asarray(hit["pos"], float), np.asarray(hit["normal"], float), hit.get("bid")
        else:
            pos, n, bid = self._ground_point(x, y), np.array([0.0, 0.0, 1.0]), None
            if pos is None:
                return False
            pos = np.array([*self._snap_xy(pos[:2]), pos[2]])
        if abs(float(n[2])) < 0.5:
            self._hint(f"Follow Me · {self._followme_profile()['name']}: click a roof or the ground, not a wall")
            return False
        return self.lathe_at(pos, key, bid=bid if n[2] > 0.5 else None, middle=self._shift()) is not None

    def lathe_at(self, pos, key=None, radius=None, height=None, bid=None, middle=False):
        """Follow Me round a circle: the lathe profile spun round the upright through *pos* (one undo step). On a
        building's roof (*bid*) a dome fits the roof; *middle* puts it at the roof's middle."""
        from shapely.geometry import Point
        from shapely.ops import polylabel

        key = key or self.fm_profile
        prof = ss.LATHE_PROFILES[key]
        pos = np.asarray(pos, float).copy()
        b = self.project.building(bid) if bid is not None else None
        if b is not None and middle:  # the centroid, unless a point further from the edges is much roomier
            c = polylabel(b.polygon, tolerance=0.05)
            g = b.polygon.centroid
            edge = b.polygon.boundary
            if b.polygon.contains(g) and edge.distance(g) >= 0.9 * edge.distance(c):
                c = g
            pos[:2] = (c.x, c.y)
        if radius is None:
            radius = LATHE_RADIUS[key]
            if b is not None and key in FIT_TO_ROOF:
                room = float(b.polygon.exterior.distance(Point(pos[:2])))
                room = min([room] + [float(r.distance(Point(pos[:2]))) for r in b.polygon.interiors])
                if room > 0.2:
                    radius = 0.9 * room
        radius = float(radius)
        height = float(radius * prof["ratio"] if height is None else height)
        V, F = ss.lathe(prof["pts"], radius, height)
        V = V + pos
        m = self._add_shape_model(prof["name"], V, F, LATHE_COLOURS.get(key, SWEEP_COLOUR), f"followme:{key}")
        self._fm_last = {"kind": "lathe", "mid": m.id, "undo": len(self.project._undo), "key": key, "pos": pos,
                         "radius": radius, "height": height}
        self.statusBar().showMessage(f"Follow Me: {prof['name'].lower()}, radius {radius:.2f} m, {height:.2f} m high "
                                     "· type a radius (or radius,height) to change it · Ctrl+Z takes it away")
        return m

    def _followme_typed(self, text) -> bool:
        if self.fm_profile == OWN:
            return self._own_typed(text)
        last = self._fm_last
        nums = _numbers(text)
        if last is None or not nums or any(v <= 0 for v in nums):
            return False
        if last["kind"] == "sweep":
            scale = nums[0]
            b = self.project.building(last["bid"])
            if b is None:
                return False
            prof = ss.SWEEP_PROFILES[last["key"]]
            V, F = ss.sweep_footprint(b.polygon, last["z"], prof["pts"], scale)
            if not self._replace_shape_model(last, V, F):
                return False
            self.fm_scale = scale
            self.statusBar().showMessage(f"Follow Me: {prof['name'].lower()} {scale:g} times as big")
            return True
        radius = nums[0]
        prof = ss.LATHE_PROFILES[last["key"]]
        height = nums[1] if len(nums) > 1 else radius * prof["ratio"]
        V, F = ss.lathe(prof["pts"], radius, height)
        if not self._replace_shape_model(last, V + last["pos"], F):
            return False
        last["radius"], last["height"] = radius, height
        self.statusBar().showMessage(f"Follow Me: {prof['name'].lower()}, radius {radius:g} m, {height:g} m high")
        return True

    # ------------------------------------------------------------------ 3D Text
    def open_3d_text(self) -> bool:
        """☰ Tools > 3D Text…: the box for the text, then click where it goes."""
        dlg = Text3DDialog(self, self.t3d)
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return False
        s = dlg.settings()
        if not s["text"].strip():
            self._hint("3D Text: there was no text to place")
            return False
        self.t3d = s
        self.set_mode("text3d")
        return True

    def _screen_right(self, x, y):
        cam = self._renderer_at(x, y).GetActiveCamera()
        dop = np.array(cam.GetDirectionOfProjection())
        up = np.array(cam.GetViewUp())
        return np.cross(dop, up)

    def _text3d_click(self, x, y) -> bool:
        if self._in_plan(x, y):
            p = self._ground_point(x, y)
            hit = None if p is None else (p, np.array([0.0, 0.0, 1.0]), False)
        else:
            hit = self._surface_hit(x, y)
            if hit is None:
                p = self._ground_point(x, y)
                hit = None if p is None else (p, np.array([0.0, 0.0, 1.0]), False)
        if hit is None:
            return False
        pos, n, _two = hit
        m = self.place_3d_text(pos, n, self._screen_right(x, y))
        if m is not None:
            self.set_mode("select")
            self._set_selection(set(), {m.id})
            self.plotter.render()
        return m is not None

    def place_3d_text(self, pos, normal, screen_right=(1.0, 0.0, 0.0), settings=None):
        """3D Text at *pos* on a face with *normal* (one undo step): the baseline's start (or middle, end) there."""
        s = dict(TEXT_DEFAULTS, **(settings or self.t3d))
        polys = ss.text_polygons(s["text"], s["family"], float(s["height"]), s["bold"], s["italic"],
                                 align=s["align"])
        if not polys:
            self._hint("3D Text: no letters to place")
            return None
        V, F = ss.text_mesh(polys, float(s["depth"]))
        right, up = text_axes(normal, screen_right)
        n = np.cross(right, up)
        origin = np.asarray(pos, float) + n * (0.005 if float(s["depth"]) <= 0 else 0.0)  # back flush; flat: just off
        Vw = ss.transform(V, ss.place_matrix(origin, right, up))
        label = " ".join(s["text"].split())
        name = f"3D Text '{label[:24]}{'…' if len(label) > 24 else ''}'"
        m = self._add_shape_model(name, Vw, F, s.get("colour", TEXT_DEFAULTS["colour"]), "3dtext")
        self.statusBar().showMessage(f"3D Text placed: {s['height']:g} m high"
                                     + (f", {s['depth']:g} m deep" if s["depth"] > 0 else ", flat")
                                     + " · Move, Rotate and Paint it like any model · Ctrl+Z takes it away")
        return m

    # ------------------------------------------------------------------ Position Camera, Walk, Look Around
    def _eye_mode_started(self, mode):
        if mode in ("walk", "look") and self.main_view.kind == "3D" and getattr(self, "parallel_3d", False):
            self.set_parallel_projection(False)  # you cannot walk in a drawing without perspective

    def _eye_camera(self):
        view = self.main_view
        if view.kind != "3D":
            view.kind = "3D"
            self._build_view_bar()
            self.render_plan()
        if getattr(self, "parallel_3d", False):
            self.set_parallel_projection(False)
        return view.renderer, view.renderer.GetActiveCamera()

    def _poscam_click(self, x, y) -> bool:
        if self._in_plan(x, y):
            p = self._ground_point(x, y)
            hit = None if p is None else (p, np.array([0.0, 0.0, 1.0]), False)
        else:
            hit = self._surface_hit(x, y)
            if hit is None:
                p = self._ground_point(x, y)
                hit = None if p is None else (p, np.array([0.0, 0.0, 1.0]), False)
        if hit is None:
            return False
        pos, n, _two = hit
        pos = np.asarray(pos, float)
        if abs(float(n[2])) < 0.5:  # a wall: stand on the ground a step in front of it
            xy = pos[:2] + np.asarray(n[:2], float) / max(float(np.linalg.norm(n[:2])), 1e-9) * 1.0
            pos = np.array([xy[0], xy[1], self.project.ground_z(xy)])
        self.position_camera(pos)
        self.set_mode("look")
        self._hint(f"Eye {self.eye_height:.2f} m above the floor · drag to look around · type another eye height "
                   "· Walk (View > Camera) to move")
        return True

    def position_camera(self, floor_point, look=None):
        """Stand at *floor_point*: the eye goes eye_height above it, looking the way the view looked (level), or
        towards plan point *look*."""
        ren, cam = self._eye_camera()
        p = np.asarray(floor_point, float)
        self._eye_floor = float(p[2])
        eye = np.array([p[0], p[1], p[2] + self.eye_height])
        if look is not None:
            d = np.array([*(np.asarray(look, float)[:2] - eye[:2]), 0.0])
        else:
            d = np.array(cam.GetDirectionOfProjection())
            if np.linalg.norm(d[:2]) < 1e-6:  # looking straight down: walk towards the top of the screen
                d = np.array(cam.GetViewUp())
            d[2] = 0.0
        if np.linalg.norm(d) < 1e-9:
            d = np.array([0.0, 1.0, 0.0])
        d /= np.linalg.norm(d)
        cam.SetPosition(*eye)
        cam.SetFocalPoint(*(eye + d * 10.0))
        cam.SetViewUp(0.0, 0.0, 1.0)
        self._nav_done(ren, 0.5)
        return eye

    def _eye_typed(self, text) -> bool:
        from .. import cad
        from ..cad import CadInputError

        try:
            h = cad.parse_length(text)
        except CadInputError:
            return False
        if h <= 0:
            return False
        self.set_eye_height(h)
        return True

    def set_eye_height(self, h: float):
        """The eye goes *h* above the floor it stands on (the camera keeps looking the same way)."""
        ren, cam = self._eye_camera()
        pos, focal = np.array(cam.GetPosition()), np.array(cam.GetFocalPoint())
        floor = self._eye_floor
        if floor is None:
            floor = self.project.ground_z(pos[:2])
            self._eye_floor = floor
        self.eye_height = float(h)
        dz = floor + self.eye_height - pos[2]
        cam.SetPosition(*(pos + (0, 0, dz)))
        cam.SetFocalPoint(*(focal + (0, 0, dz)))
        cam.SetViewUp(0.0, 0.0, 1.0)
        self._nav_done(ren, 0.5)
        self.statusBar().showMessage(f"Eye height {self.eye_height:.2f} m")

    def _abort_walk(self, name):
        self.plotter.iren.interactor.GetCommand(self._walk_obs[name]).SetAbortFlag(1)

    def _walk_press(self, obj, _event):
        mode = self.click_mode
        if mode == "smoove" and not getattr(self, "is_presenting", False):  # Sandbox: drag a hill up
            x, y = obj.GetEventPosition()
            if self._view_at(x, y) is self.main_view and self._smoove_press(x, y):
                self._abort_walk("press")
            return
        if mode not in DRAG_CAMERA_TOOLS or getattr(self, "is_presenting", False):
            return
        x, y = obj.GetEventPosition()
        if self._view_at(x, y) is not self.main_view:
            return
        self._eye_camera()
        self._walk = {"mode": mode, "start": (x, y), "last": (x, y), "pos": (x, y),
                      "t": QtCore.QElapsedTimer()}
        self._walk["t"].start()
        if mode == "walk":
            self._walk_timer.start()
        self._camera_moving(True)
        self._abort_walk("press")

    def _walk_move(self, obj, _event):
        if self._sb_drag is not None:
            self._smoove_move(*obj.GetEventPosition())
            self._abort_walk("move")
            return
        w = self._walk
        if w is None:
            return
        x, y = obj.GetEventPosition()
        w["pos"] = (x, y)
        if w["mode"] == "look":
            lx, ly = w["last"]
            w["last"] = (x, y)
            if x != lx or y != ly:
                self.look_by(-(x - lx) * LOOK_DEGREES, (y - ly) * LOOK_DEGREES)
        self._abort_walk("move")

    def _walk_release(self, obj, _event):
        if self._sb_drag is not None:
            self._smoove_release()
            self._abort_walk("release")
            return
        if self._walk is None:
            return
        self._walk_stop()
        self._abort_walk("release")

    def _walk_stop(self):
        if getattr(self, "_walk", None) is None:
            return
        self._walk = None
        self._walk_timer.stop()
        self._camera_moving(False)

    def look_by(self, yaw_deg: float, pitch_deg: float):
        """Look Around: turn the head *yaw_deg* left and *pitch_deg* up, standing still."""
        ren, cam = self._eye_camera()
        pos = np.array(cam.GetPosition())
        cam.SetFocalPoint(*look_around(pos, cam.GetFocalPoint(), yaw_deg, pitch_deg))
        cam.SetViewUp(0.0, 0.0, 1.0)
        self._nav_done(ren, 0.5)

    def _walk_blocked(self, a, b) -> bool:
        """Would a step from eye *a* to *b* go through a building's wall?"""
        from shapely.geometry import LineString

        if np.linalg.norm(b[:2] - a[:2]) < 1e-9:
            return False
        seg = LineString([tuple(a[:2]), tuple(b[:2])])
        hb, _hm = self._hidden_now()
        z = float(min(a[2], b[2]))
        for bld in self.project.buildings:
            if bld.id in hb or not (bld.base_z - 0.05 <= z <= bld.roof_z):
                continue
            if seg.intersects(bld.polygon.boundary):
                return True
        return False

    def walk_by(self, forward=0.0, right=0.0, up=0.0, yaw_deg=0.0, through=False) -> bool:
        """Walk: step and turn (walls stop the step unless *through*). False when a wall stopped it."""
        ren, cam = self._eye_camera()
        pos, focal = np.array(cam.GetPosition()), np.array(cam.GetFocalPoint())
        p2, f2 = walk_camera(pos, focal, forward, right, up, 0.0)
        stopped = bool(not through and (forward or right) and self._walk_blocked(pos, p2))
        if stopped:
            p2, f2 = pos + (0, 0, up), focal + (0, 0, up)
        if yaw_deg:
            f2 = look_around(p2, f2, yaw_deg, 0.0)
        cam.SetPosition(*p2)
        cam.SetFocalPoint(*f2)
        cam.SetViewUp(0.0, 0.0, 1.0)
        if up and self._eye_floor is not None:
            self.eye_height = float(p2[2] - self._eye_floor)
        self._nav_done(ren, 0.5)
        return not stopped

    def _walk_tick(self):
        w = self._walk
        if w is None or w["mode"] != "walk":
            self._walk_timer.stop()
            return
        dt = min(w["t"].restart() / 1000.0, 0.1)
        iren = self.plotter.iren.interactor
        (x0, y0), (x, y) = w["start"], w["pos"]
        dx, dy = x - x0, y - y0
        dx = 0 if abs(dx) < DEAD_PX else dx - math.copysign(DEAD_PX, dx)
        dy = 0 if abs(dy) < DEAD_PX else dy - math.copysign(DEAD_PX, dy)
        if not dx and not dy:
            return
        run = 3.0 if iren.GetControlKey() else 1.0
        through = bool(iren.GetAltKey()) if hasattr(iren, "GetAltKey") else False
        if iren.GetShiftKey():
            ok = self.walk_by(right=dx * WALK_SPEED * 0.75 * run * dt, up=dy * WALK_SPEED * 0.5 * run * dt,
                              through=through)
        else:
            ok = self.walk_by(forward=dy * WALK_SPEED * run * dt, yaw_deg=-dx * TURN_SPEED * dt, through=through)
        if not ok:
            self.statusBar().showMessage("A wall is in the way (hold Alt to walk through)")

    def walk_key(self, key, run=False):
        """Arrow keys in Walk / Look Around: Up and Down step 0.5 m (Ctrl: 1.5 m), Left and Right turn 5°."""
        step = 1.5 if run else 0.5
        if key == Qt.Key_Up:
            self.walk_by(forward=step)
        elif key == Qt.Key_Down:
            self.walk_by(forward=-step)
        elif key == Qt.Key_Left:
            self.walk_by(yaw_deg=5.0)
        elif key == Qt.Key_Right:
            self.walk_by(yaw_deg=-5.0)

    # ------------------------------------------------------------------ Protractor
    def _plan_point(self, x, y, base=None):
        """A point for the Protractor and Rotated Rectangle: on the model or the ground, snapped like drawing."""
        p = self._tape_point(x, y) if self.click_mode == "protractor" and not self._in_plan(x, y) else None
        if p is None:
            p = self._ground_point(x, y)
        if p is None:
            return None
        p = np.asarray(p, float)
        b3 = None if base is None else np.asarray(base, float)
        xy = self._cad_xy(p[:2], b3, (x, y))[0]
        out = np.array([xy[0], xy[1], p[2] if base is None else float(base[2])])
        if base is not None and hasattr(self, "_rrect_inferred"):  # parallel / square to an edge (ui/rectaxes.py)
            out = self._rrect_inferred(x, y, base, out)
        return out

    def _protractor_plane_point(self, x, y, centre, normal):
        """Point on the active protractor plane *(centre, normal)* under screen *(x, y)*."""
        c = np.asarray(centre, float)[:3]
        n = np.asarray(normal, float)[:3]
        if abs(n[2]) >= 0.999:
            return self._plan_point(x, y, c)
        if hasattr(self, "_display_ray"):
            try:
                o, d = self._display_ray(x, y)
                hit = ray_plane_intersect(o, d, c, n)
                if hit is not None:
                    return hit
            except Exception:
                pass
        p = self._tape_point(x, y) if hasattr(self, "_tape_point") else None
        if p is not None:
            p3 = np.asarray(p, float)[:3]
            return p3 - n * float(np.dot(p3 - c, n))
        return None

    def _protractor_click(self, x, y) -> bool:
        st = self._su_state
        if st is None or st.get("mode") != "protractor":
            plane = self._pg_hover_plane(x, y) if hasattr(self, "_pg_hover_plane") else None
            if plane is not None:
                p, normal, label = plane
                if abs(normal[2]) >= 0.999 and label == "On Blue Axis":
                    snapped = self._plan_point(x, y)
                    if snapped is not None:
                        p = snapped
            else:
                p = self._plan_point(x, y)
                normal = np.array([0.0, 0.0, 1.0], float)
                label = "On Blue Axis"
            if p is None:
                return False
            self._su_state = {"mode": "protractor", "c": np.asarray(p, float)[:3], "n": np.asarray(normal, float)[:3],
                              "label": label, "u": None, "u3": None}
            if hasattr(self, "_pg_show"):
                locked = getattr(self, "_pg_locked_plane", None) is not None
                self._pg_show(p, normal, label=label, locked=locked)
            self._hint("Protractor: click a point on the base line, or type an angle (30, -45, or 4:12) · Esc cancels")
            return True
        c = np.asarray(st["c"], float)[:3]
        n = np.asarray(st.get("n", (0.0, 0.0, 1.0)), float)[:3]
        q = self._protractor_plane_point(x, y, c, n)
        if q is None:
            return False
        if st["u"] is None:
            d3 = np.asarray(q, float)[:3] - c
            d3 = d3 - n * float(np.dot(d3, n))
            d3n = float(np.linalg.norm(d3))
            if d3n < 1e-6:
                return False
            u3 = d3 / d3n
            st["u3"] = u3
            u2 = u3[:2]
            u2n = float(np.linalg.norm(u2))
            st["u"] = (u2 / u2n) if u2n > 1e-9 else np.array([1.0, 0.0])
            if hasattr(self, "_pg_show"):
                self._pg_show(c, n, label=st.get("label", "On Face"), base_u=u3)
            self._hint("Protractor: click or type the angle (30, -45, or a slope 4:12) · Esc cancels")
            return True
        ang = self._protractor_angle(q)
        if abs(n[2]) >= 0.999:
            return self.add_angle_guide(c, st["u"], ang)
        return self.add_3d_angle_guide(c, n, st["u3"], ang)

    def _protractor_angle(self, q) -> float:
        st = self._su_state
        n = np.asarray(st.get("n", (0.0, 0.0, 1.0)), float)[:3]
        if abs(n[2]) >= 0.999 and st.get("u3") is None:
            a = signed_angle(st["u"], q[:2] - st["c"][:2])
        else:
            u3 = st.get("u3")
            if u3 is None:
                u3 = np.array([st["u"][0], st["u"][1], 0.0], float)
            a = signed_angle_in_plane(u3, np.asarray(q, float)[:3] - np.asarray(st["c"], float)[:3], n)
        if self._snap_step():
            a = round(a / 15.0) * 15.0
        return a

    def _protractor_preview(self, x, y):
        st = self._su_state
        c = np.asarray(st["c"], float)[:3]
        n = np.asarray(st.get("n", (0.0, 0.0, 1.0)), float)[:3]
        q = self._protractor_plane_point(x, y, c, n)
        if q is None:
            return
        q = np.asarray(q, float)[:3]
        lift = n * 0.03
        label_name = st.get("label", "On Face")
        if st["u"] is None:
            d3 = (q - c) - n * float(np.dot(q - c, n))
            _n2, ref_u, _v = plane_basis(n)
            ang = signed_angle_in_plane(ref_u, d3, n) if float(np.linalg.norm(d3)) > 1e-6 else 0.0
            if hasattr(self, "_pg_show"):
                self._pg_show(c, n, label=label_name, base_u=d3 if float(np.linalg.norm(d3)) > 1e-6 else None,
                              render=False)
            self._show_preview([np.vstack([c + lift, q + lift])], [q + lift], [f"Base line {ang:.1f}°"])
            return
        a = self._protractor_angle(q)
        u3 = st.get("u3")
        if u3 is None:
            u3 = np.array([st["u"][0], st["u"][1], 0.0], float)
        d_in = (q - c) - n * float(np.dot(q - c, n))
        r = max(float(np.linalg.norm(d_in)), 0.5)
        v3 = rotate_in_plane(u3, n, a)
        reach = self._guide_reach() if hasattr(self, "_guide_reach") else 100.0
        arc = [c + lift + rotate_in_plane(u3, n, a * k / 24.0) * (r * 0.6) for k in range(25)]
        lines = [
            np.vstack([c + lift, c + lift + u3 * r]),
            np.vstack([c + lift - v3 * reach, c + lift + v3 * reach]),
            np.vstack(arc),
        ]
        if hasattr(self, "_pg_show"):
            self._pg_show(c, n, label=label_name, base_u=u3, angle_deg=a, render=False)
        lbl_pt = c + lift + rotate_in_plane(u3, n, a * 0.5) * (r * 0.7)
        self._show_preview(lines, [lbl_pt], [f"{a:.1f}°"])

    def _protractor_typed(self, text) -> bool:
        st = self._su_state
        a = parse_angle(text)
        if a is None:
            return False
        n = np.asarray(st.get("n", (0.0, 0.0, 1.0)), float)[:3]
        if abs(n[2]) >= 0.999:
            u = st["u"] if st["u"] is not None else np.array([1.0, 0.0])
            return self.add_angle_guide(st["c"], u, a)
        u3 = st.get("u3")
        if u3 is None:
            _n2, u3, _v = plane_basis(n)
        return self.add_3d_angle_guide(st["c"], n, u3, a)

    def add_angle_guide(self, centre, base_u, degrees: float) -> bool:
        """A guide line through *centre* at *degrees* from the base line direction *base_u*."""
        c = np.asarray(centre, float)
        u = turn(np.asarray(base_u, float) / np.linalg.norm(base_u), degrees)
        self.project.add_guide(c[:2].copy(), u, float(c[2]))
        self._su_state = None
        self._cancel_drawing()
        if hasattr(self, "_pg_clear"):
            self._pg_clear(render=False)
        self._snap_cache = None
        self.render_guides()
        self._hint("protractor")
        self.statusBar().showMessage(f"Guide line at {degrees:.1f}° · drawing snaps to it · Edit > Delete Guides "
                                     "removes guides")
        return True

    def add_3d_angle_guide(self, centre, normal, base_u, degrees: float) -> bool:
        """Place a true 3D angled guide line through *centre* on the plane *(centre, normal)* at *degrees* from *base_u*."""
        if self.click_mode == "protractor" and getattr(self, "_protractor_measure", False):
            self._su_state = None
            self._cancel_drawing()
            if hasattr(self, "_pg_clear"):
                self._pg_clear(render=False)
            msg = f"Angle {float(degrees):.1f}° (measured only, no guide · tap Ctrl to make guides again)"
            if hasattr(self, "cmd_bar"):
                self.cmd_bar.log(msg)
            self.statusBar().showMessage(msg)
            return True
        c3 = np.asarray(centre, float).ravel()[:3]
        n, u_base, _v = plane_basis(normal, base_u=base_u)
        u3 = rotate_in_plane(u_base, n, float(degrees))
        u3n = float(np.linalg.norm(u3))
        if u3n < 1e-12:
            return False
        u3 = u3 / u3n
        self.project.add_guide(c3.copy(), u3.copy())
        self._su_state = None
        self._cancel_drawing()
        if hasattr(self, "_pg_clear"):
            self._pg_clear(render=False)
        self._snap_cache = None
        self.render_guides()
        self._hint("protractor")
        self.statusBar().showMessage(f"3D guide line at {float(degrees):.1f}° on face · Edit > Delete Guides removes guides")
        return True

    # ------------------------------------------------------------------ Rotated Rectangle
    def _rrect_click(self, x, y) -> bool:
        st = self._su_state
        if st is None or st.get("mode") != "rrect":
            p = self._plan_point(x, y)
            if p is None:
                return False
            self._su_state = {"mode": "rrect", "pts": [p]}
            if hasattr(self, "_pg_show"):
                self._pg_show(p, np.array([0.0, 0.0, 1.0]), label="On Blue Axis")
            self._hint("Rotated Rectangle: click the end of the first side, or type its length · Esc cancels")
            return True
        q = self._plan_point(x, y, st["pts"][-1])
        if q is None:
            return False
        return self._rrect_point(q)

    def _rrect_point(self, q) -> bool:
        st = self._su_state
        pts = st["pts"]
        if len(pts) == 1:
            if np.linalg.norm(q[:2] - pts[0][:2]) < 0.01:
                return False
            pts.append(np.asarray(q, float))
            if hasattr(self, "_rrect_side_done"):  # its guide goes (ui/rectaxes.py)
                self._rrect_side_done()
            if hasattr(self, "_pg_clear"):
                self._pg_clear(render=False)
            self._hint("Rotated Rectangle: click or type the width (minus: the other side) · Esc cancels")
            return True
        w = side_offset(pts[0], pts[1], q)
        if hasattr(self, "_rrect_width"):  # in snap steps unless it snapped (ui/rectaxes.py)
            w = self._rrect_width(q)
        return self._rrect_finish(w)

    def _rrect_finish(self, width) -> bool:
        if hasattr(self, "_clear_rect_guide"):  # ui/rectaxes.py
            self._clear_rect_guide()
        if hasattr(self, "_pg_clear"):
            self._pg_clear(render=False)
        a, b = self._su_state["pts"][:2]
        poly = rotated_rectangle(a, b, width)
        self._su_state = None
        self._cancel_drawing()
        if poly.area < 0.01:
            self._hint("Rotated Rectangle: too thin · try again")
            return False
        return self._create_building(poly)

    def _rrect_preview(self, x, y):
        st = self._su_state
        pts = st["pts"]
        q = self._plan_point(x, y, pts[-1])
        if q is None:
            return
        z = self._ground_overlay_z(pts[0][2], 0.002) if hasattr(self, "_ground_overlay_z") else pts[0][2] + 0.002
        if len(pts) == 1:
            d = q[:2] - pts[0][:2]
            if hasattr(self, "_pg_show"):
                bu = np.array([d[0], d[1], 0.0], float) if float(np.linalg.norm(d)) > 1e-6 else None
                self._pg_show(pts[0], np.array([0.0, 0.0, 1.0]), label="On Blue Axis", base_u=bu, render=False)
            label = f"{np.linalg.norm(d):.2f} m at {signed_angle((1, 0), d):.1f}°"
            if hasattr(self, "_rrect_side_label"):  # from the red axis, "parallel to the edge" (ui/rectaxes.py)
                label = self._rrect_side_label(d)
            self._show_preview([np.array([[*pts[0][:2], z], [*q[:2], z]])], [[*q[:2], z]], [label])
            if hasattr(self, "_show_rect_guide"):  # the dashed guide and the edge it follows (ui/rectaxes.py)
                self._show_rect_guide(pts[0][:2], q[:2], z)
            return
        w = side_offset(pts[0], pts[1], q)
        if hasattr(self, "_rrect_width"):  # in snap steps unless it snapped; the guide goes (ui/rectaxes.py)
            self._clear_rect_guide()
            w = self._rrect_width(q)
        r = np.asarray(rotated_rectangle(pts[0], pts[1], w).exterior.coords)[:, :2]
        length = float(np.linalg.norm(pts[1][:2] - pts[0][:2]))
        self._show_preview([np.column_stack([r, np.full(len(r), z)])], [[*r[:4].mean(0), z]],
                           [f"{length:.2f} × {abs(w):.2f} m"])

    def _rrect_typed(self, text) -> bool:
        """Typed while drawing: ``12`` (along the mouse), ``12,30`` or ``12<30`` (the angle from the red axis) or
        ``12,8,30`` (length, width, angle: done at once) for the first side; then the width (``-8``: the other side)."""
        from .. import cad
        from ..cad import CadInputError

        st = self._su_state
        pts = st["pts"]
        x, y = self.plotter.iren.interactor.GetEventPosition()
        cur = self._plan_point(x, y, pts[-1])
        red = self.draw_axes()[0] if hasattr(self, "draw_axes") else 0.0  # turned drawing axes (ui/rectaxes.py)
        if len(pts) == 1:
            nums = _numbers(text.strip().replace("<", ","))  # length<angle, as AutoCAD's polar points
            if not nums or len(nums) > 3 or nums[0] <= 0:
                return False
            length = nums[0]
            if len(nums) > 1:  # length,angle or length,width,angle
                d = turn((1.0, 0.0), red + nums[-1])
            else:
                d = None if cur is None else cur[:2] - pts[0][:2]
                if d is None or np.linalg.norm(d) < 1e-9:
                    d = turn((1.0, 0.0), red)
                d = d / np.linalg.norm(d)
            self.cmd_bar.log(f"Rotated Rectangle: {text}")
            if not self._rrect_point(np.array([*(pts[0][:2] + d * length), pts[0][2]])):
                return False
            return self._rrect_finish(nums[1]) if len(nums) == 3 else True
        try:
            w = cad.parse_length(text)
        except CadInputError:
            return False
        self.cmd_bar.log(f"Rotated Rectangle: width {text}")
        if w < 0:  # minus: the other side from the mouse
            return self._rrect_finish(w if cur is None or side_offset(pts[0], pts[1], cur) >= 0 else -w)
        side = -1.0 if cur is not None and side_offset(pts[0], pts[1], cur) < 0 else 1.0
        return self._rrect_finish(side * abs(w))

    # ------------------------------------------------------------------ Scale grips (SketchUp's corners and Ctrl)
    def _scale_origin(self, lo, hi, pos, ctr, base=None):
        """Where Scale holds still: pressed near a corner of the selection's plan box, the opposite corner (as when
        SketchUp's corner grip is dragged); elsewhere, or with Ctrl, the middle. With *base* (Project.item_pose or
        roof_pose) the box is the one the grips are on, turned with the building (stretch.pose_angle)."""
        lo, hi = np.asarray(lo, float)[:2], np.asarray(hi, float)[:2]
        if self.plotter.iren.interactor.GetControlKey():
            self._hint("Scale about the middle (Ctrl) · type a factor like 2 to make it exact")
            return np.asarray(ctr, float)
        turn = stretch.pose_angle(self.project, base) if base is not None else 0.0
        if turn and (bounds := self.project._pose_bounds(base, turn)) is not None:
            lo, hi = (np.asarray(p, float)[:2] for p in bounds)
        corners = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
        if turn:
            corners = corners @ stretch.turned(turn)[:2, :2].T
        d = np.linalg.norm(corners - np.asarray(pos, float)[:2], axis=1)
        k = int(np.argmin(d))
        reach = max(SCALE_GRIP * float(np.min(hi - lo)), 0.3)
        if d[k] <= reach:
            self._hint("Scale about the opposite corner (Ctrl+press: about the middle) · type a factor to make it exact")
            return corners[(k + 2) % 4]
        self._hint("Scale about the middle (press near a corner to keep the opposite corner still)")
        return np.asarray(ctr, float)

    # ------------------------------------------------------------------ Tape Measure resizes the model
    def _su_ask(self, title, text) -> bool:
        """A yes / no question (tests answer it through *auto_answer*)."""
        auto = getattr(self, "auto_answer", None)
        if auto is not None:
            return bool(auto)
        box = QtWidgets.QMessageBox.question(self, title, text,
                                             QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                                             QtWidgets.QMessageBox.No)
        return box == QtWidgets.QMessageBox.Yes

    def _rescale_typed(self, text) -> bool:
        """After a measurement, a typed length with the Measure tool resizes the whole model so that the
        measurement is that long (SketchUp asks "Do you want to resize the model?")."""
        from .. import cad
        from ..cad import CadInputError

        if self._tape_start is not None or getattr(self, "_guide", None) is not None or not self.measurements:
            return False
        try:
            want = cad.parse_length(text)
        except CadInputError:
            return False
        a, b, dist = self.measurements[-1]
        if want <= 0 or dist < 1e-6:
            return False
        f = want / dist
        if not self._su_ask("Resize the model", f"The last measurement is {dist:.3f} m. Resize the whole model so it is "
                                                f"{want:g} m?\n\nEverything becomes {f:.4g} times as big."):
            self.statusBar().showMessage("The model was not resized")
            return True
        return self.rescale_model(f, a)

    def rescale_model(self, factor, origin=(0.0, 0.0, 0.0)) -> bool:
        """Everything in the model (buildings and models) becomes *factor* times as big about *origin* (one undo
        step); the measurements go."""
        prj = self.project
        bids = [b.id for b in prj.buildings]
        mids = [m.id for m in prj.models]
        if not bids and not mids:
            return False
        o = np.asarray(origin, float)
        prj.scale_items(bids, mids, float(factor), origin=(float(o[0]), float(o[1])))
        self.clear_measurements(undo=False)  # the resize's own undo step brings them back
        self._after_model_change()
        self.reset_view()
        self.statusBar().showMessage(f"The model is {factor:.4g} times as big (Ctrl+Z undoes it)")
        return True

    # ------------------------------------------------------------------ Sandbox commands
    def _cmd_terrain(self):
        self.set_mode("sbscratch")
        self.cmd_bar.log("From Scratch: click two corners on the ground (type the grid spacing first)")

    def _cmd_contours(self):
        self.terrain_from_contours()

    def _cmd_smoove(self):
        self.set_mode("smoove")
        self.cmd_bar.log("Smoove: press on a terrain and drag up or down (type the radius first)")

    def _cmd_stamp(self):
        self.set_mode("stamp")
        self.cmd_bar.log("Stamp: click a building standing on a terrain (type the offset first)")

    def _cmd_drape(self):
        self.drape_selection()

    # ------------------------------------------------------------------ typed commands
    def _cmd_followme(self):
        self.set_mode("followme")
        self._followme_hint()
        self.cmd_bar.log("Follow Me: click a building (or a roof for a dome) · Tab: next profile · ☰ Tools > "
                         "Follow Me lists them")

    def _cmd_3dtext(self):
        self.open_3d_text()

    def _cmd_walk(self):
        self.set_mode("walk")
        self.cmd_bar.log("Walk: hold the left button and move the mouse · arrows step and turn")

    def _cmd_lookaround(self):
        self.set_mode("look")
        self.cmd_bar.log("Look Around: drag to turn your head")

    def _cmd_camera(self):
        self.set_mode("poscam")
        self.cmd_bar.log("Position Camera: click where to stand, then type an eye height")

    def _cmd_angle(self):
        self.set_mode("protractor")
        self.cmd_bar.log("Protractor: click the centre, a point on the base line, then the angle")

    def _cmd_box(self):
        self.set_mode("rrect")
        self.cmd_bar.log("Rotated Rectangle: click two corners, then the width")


def _numbers(text) -> list:
    """Numbers typed as ``3``, ``3,5``, ``3 5`` or ``3;5`` (a trailing m is fine)."""
    out = []
    for part in str(text or "").replace(";", ",").replace(" ", ",").split(","):
        part = part.strip().lower().rstrip("m").strip()
        if not part:
            continue
        try:
            out.append(float(part))
        except ValueError:
            return []
    return out
