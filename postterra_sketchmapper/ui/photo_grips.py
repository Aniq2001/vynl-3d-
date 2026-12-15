"""Direct on-canvas resize/rotate grips and 2-click SketchUp-style placement for ground photos (.tif, .png, .jpg).

* **Direct grips on any selected ground photo**: In Select or Move mode, a single selected flat ground photo shows
  screen-space corner handles (proportional resize by default; Shift = free non-uniform stretch; Ctrl = about the
  centre), side handles (stretch one side), and a top rotate handle. Dragging inside the photo still moves it as
  usual, so users never have to switch back and forth between Move, Scale, and Rotate buttons.
* **Interactive 2-click (or click-and-drag) placement**: Importing a non-georeferenced image starts a live textured
  preview on the ground — pick corner 1, move or drag to size it smoothly in real time (Shift = free stretch,
  Ctrl = from centre, or type a width like ``25`` or ``25,18``), and pick corner 2 (or release) to place it.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

MIN_PHOTO_SIZE = 0.05  # m: smallest width or height when dragging a photo corner or placing one
ROTATE_GRIP = 4  # grip index: 0-3 corners (UL, UR, LR, LL), 4 rotate handle, 5-8 side midpoints
GRIP_PICK_PX = 11.0  # screen pixels within which a press grabs a handle
DRAG_START_PX = 4  # pixels moved before a click becomes a drag
PLACE_DRAG_PX = 6  # pixels moved during placement press-drag to commit on release
PREVIEW_ACTOR = "_photo_place_preview"
PREVIEW_FRAME_ACTOR = "_photo_place_frame"

_GRIP_SIGNS: dict[int, tuple[int, int]] = {
    0: (-1, 1),   # UL
    1: (1, 1),    # UR
    2: (1, -1),   # LR
    3: (-1, -1),  # LL
    5: (0, 1),    # top
    6: (1, 0),    # right
    7: (0, -1),   # bottom
    8: (-1, 0),   # left
}

_PAIR_SEP_RE = re.compile(r"\s*[,;xX×]\s*")
_GRIP_CURSORS = (
    Qt.SizeHorCursor,
    Qt.SizeVerCursor,
    Qt.SizeBDiagCursor,
    Qt.SizeFDiagCursor,
    Qt.PointingHandCursor,
)


# =========================================================================== pure geometry helpers (no Qt)
def _unit(v, fallback=(0.0, 0.0, 1.0)) -> np.ndarray:
    a = np.asarray(v, float).ravel()[:3]
    n = float(np.linalg.norm(a))
    return a / n if n > 1e-12 else np.asarray(fallback, float)


def is_photo_ground(m) -> bool:
    """True when *m* is a single-quad flat ground photo (such as an imported .tif/.png/.jpg ground image)."""
    if m is None:
        return False
    parts = getattr(m, "parts", None)
    if not parts or len(parts) != 1:
        return False
    p = parts[0]
    if getattr(p, "name", "") != "photo" or getattr(p, "image", None) is None:
        return False
    verts = np.asarray(getattr(p, "vertices", ()), float)
    faces = np.asarray(getattr(p, "faces", ()), int)
    if verts.shape != (4, 3) or len(faces) != 2:
        return False
    if not np.all(np.isfinite(verts)):
        return False
    if float(np.max(np.abs(verts[:, 2]))) > 1e-3:
        return False
    return True


def is_only_photo_grounds(project, bids, mids) -> bool:
    """True when the selection contains at least one flat ground photo and nothing else."""
    if bids or not mids:
        return False
    return all(is_photo_ground(project.model(mid)) for mid in mids)


def photo_world_corners(m) -> np.ndarray:
    """World (4, 3) corners [UL, UR, LR, LL] of a ground photo ModelObject."""
    verts = np.asarray(m.parts[0].vertices, float)
    mat = np.asarray(m.matrix, float)
    return verts @ mat[:3, :3].T + mat[:3, 3]


def _photo_frame(corners: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Return ``(center, u_hat, v_hat, n_hat, width, height)`` for world corners [UL, UR, LR, LL]."""
    w = np.asarray(corners, float)
    center = w.mean(axis=0)
    eu = 0.5 * ((w[1] - w[0]) + (w[2] - w[3]))
    ev = 0.5 * ((w[0] - w[3]) + (w[1] - w[2]))
    width = max(float(np.linalg.norm(eu)), 1e-6)
    height = max(float(np.linalg.norm(ev)), 1e-6)
    u_hat = eu / width
    v_raw = ev - float(np.dot(ev, u_hat)) * u_hat
    v_hat = _unit(v_raw, (0.0, 1.0, 0.0))
    n_hat = _unit(np.cross(u_hat, v_hat), (0.0, 0.0, 1.0))
    return center, u_hat, v_hat, n_hat, width, height


def photo_grip_points(corners: np.ndarray, rotate_offset: float | None = None) -> list[np.ndarray]:
    """Return 9 world grip points: 0-3 corners (UL, UR, LR, LL), 4 rotate handle, 5-8 side midpoints."""
    w = np.asarray(corners, float)
    _c, _u, v_hat, _n, width, height = _photo_frame(w)
    top = 0.5 * (w[0] + w[1])
    right = 0.5 * (w[1] + w[2])
    bottom = 0.5 * (w[2] + w[3])
    left = 0.5 * (w[3] + w[0])
    stem = float(rotate_offset) if rotate_offset is not None else max(0.08 * max(width, height), 0.35)
    rot = top + v_hat * stem
    return [w[0], w[1], w[2], w[3], rot, top, right, bottom, left]


def _anchor_point(corners: np.ndarray, handle_idx: int, by_center: bool) -> np.ndarray:
    w = np.asarray(corners, float)
    if by_center:
        return w.mean(axis=0)
    if handle_idx in (0, 1, 2, 3):
        return w[(handle_idx + 2) % 4]
    if handle_idx == 5:  # top -> bottom midpoint
        return 0.5 * (w[2] + w[3])
    if handle_idx == 6:  # right -> left midpoint
        return 0.5 * (w[0] + w[3])
    if handle_idx == 7:  # bottom -> top midpoint
        return 0.5 * (w[0] + w[1])
    if handle_idx == 8:  # left -> right midpoint
        return 0.5 * (w[1] + w[2])
    return w.mean(axis=0)


def _scale_matrix_in_frame(
    base_matrix: np.ndarray,
    c0: np.ndarray,
    new_c: np.ndarray,
    u_hat: np.ndarray,
    v_hat: np.ndarray,
    n_hat: np.ndarray,
    sx: float,
    sy: float,
) -> np.ndarray:
    rot = np.column_stack([u_hat, v_hat, n_hat])
    lin = rot @ np.diag([float(sx), float(sy), 1.0]) @ rot.T
    t = np.eye(4, dtype=float)
    t[:3, :3] = lin
    t[:3, 3] = np.asarray(new_c, float) - lin @ np.asarray(c0, float)
    return t @ np.asarray(base_matrix, float)


def resize_photo_matrix(
    base_matrix: np.ndarray,
    local_verts: np.ndarray,
    handle_idx: int,
    mouse_world: np.ndarray,
    *,
    free: bool = False,
    by_center: bool = False,
    snap_step: float = 0.0,
) -> tuple[np.ndarray, float, float]:
    """Compute new 4x4 matrix and ``(width, height)`` when dragging grip *handle_idx* to *mouse_world*."""
    base = np.asarray(base_matrix, float)
    lv = np.asarray(local_verts, float)
    w = lv @ base[:3, :3].T + base[:3, 3]
    c0, u_hat, v_hat, n_hat, w0, h0 = _photo_frame(w)
    su, sv = _GRIP_SIGNS[handle_idx]
    anchor = _anchor_point(w, handle_idx, by_center)
    delta = np.asarray(mouse_world, float).ravel()[:3] - anchor
    mult = 2.0 if by_center else 1.0

    def _snap(val: float) -> float:
        if snap_step and snap_step > 0.0:
            return max(MIN_PHOTO_SIZE, round(val / snap_step) * snap_step)
        return max(MIN_PHOTO_SIZE, val)

    if su != 0 and sv != 0:  # corner grip
        raw_w = max(MIN_PHOTO_SIZE, mult * float(np.dot(delta, u_hat)) * su)
        raw_h = max(MIN_PHOTO_SIZE, mult * float(np.dot(delta, v_hat)) * sv)
        if not free:
            scale = max(raw_w / w0, raw_h / h0, MIN_PHOTO_SIZE / min(w0, h0))
            new_w = _snap(w0 * scale)
            new_h = max(MIN_PHOTO_SIZE, new_w * (h0 / w0))
        else:
            new_w = _snap(raw_w)
            new_h = _snap(raw_h)
    elif su != 0:  # left/right side grip
        new_w = _snap(max(MIN_PHOTO_SIZE, mult * float(np.dot(delta, u_hat)) * su))
        new_h = h0
    else:  # top/bottom side grip
        new_w = w0
        new_h = _snap(max(MIN_PHOTO_SIZE, mult * float(np.dot(delta, v_hat)) * sv))

    if by_center:
        new_c = c0
    else:
        new_c = anchor + (0.5 * new_w * su) * u_hat + (0.5 * new_h * sv) * v_hat

    mat = _scale_matrix_in_frame(base, c0, new_c, u_hat, v_hat, n_hat, new_w / w0, new_h / h0)
    return mat, float(new_w), float(new_h)


def set_photo_size_matrix(
    base_matrix: np.ndarray,
    local_verts: np.ndarray,
    target_w: float,
    target_h: float,
    *,
    handle_idx: int | None = None,
    by_center: bool = True,
) -> np.ndarray:
    """Compute a 4x4 matrix setting exact ``(target_w, target_h)`` on a ground photo."""
    base = np.asarray(base_matrix, float)
    lv = np.asarray(local_verts, float)
    w = lv @ base[:3, :3].T + base[:3, 3]
    c0, u_hat, v_hat, n_hat, w0, h0 = _photo_frame(w)
    nw = max(MIN_PHOTO_SIZE, float(target_w))
    nh = max(MIN_PHOTO_SIZE, float(target_h))
    if handle_idx in _GRIP_SIGNS and not by_center:
        su, sv = _GRIP_SIGNS[handle_idx]
        anchor = _anchor_point(w, handle_idx, False)
        new_c = anchor + (0.5 * nw * su) * u_hat + (0.5 * nh * sv) * v_hat
    else:
        new_c = c0
    return _scale_matrix_in_frame(base, c0, new_c, u_hat, v_hat, n_hat, nw / w0, nh / h0)


def rotate_photo_matrix(
    base_matrix: np.ndarray,
    local_verts: np.ndarray,
    angle_deg: float,
) -> np.ndarray:
    """Rotate a ground photo around its own centre and surface normal by *angle_deg*."""
    base = np.asarray(base_matrix, float)
    lv = np.asarray(local_verts, float)
    w = lv @ base[:3, :3].T + base[:3, 3]
    c0, _u, _v, n_hat, _w0, _h0 = _photo_frame(w)
    rad = math.radians(float(angle_deg))
    c, s = math.cos(rad), math.sin(rad)
    nx, ny, nz = (float(x) for x in n_hat)
    k = np.array([[0.0, -nz, ny], [nz, 0.0, -nx], [-ny, nx, 0.0]], float)
    r3 = np.eye(3) + s * k + (1.0 - c) * (k @ k)
    t = np.eye(4, dtype=float)
    t[:3, :3] = r3
    t[:3, 3] = c0 - r3 @ c0
    return t @ base


def corners_for_placement(
    p0,
    p1,
    aspect_wh: float,
    *,
    free: bool = False,
    by_center: bool = False,
    snap_step: float = 0.0,
) -> tuple[np.ndarray, float, float]:
    """Return ``(corners_xy [UL, UR, LR, LL], width, height)`` for 2-point image placement on the ground."""
    x0, y0 = float(p0[0]), float(p0[1])
    x1, y1 = float(p1[0]), float(p1[1])
    aspect = max(float(aspect_wh), 1e-4)
    dx = x1 - x0
    dy = y1 - y0
    sx = 1.0 if dx >= 0.0 else -1.0
    sy = 1.0 if dy >= 0.0 else -1.0
    mult = 2.0 if by_center else 1.0

    def _snap(val: float) -> float:
        if snap_step and snap_step > 0.0:
            return max(MIN_PHOTO_SIZE, round(val / snap_step) * snap_step)
        return max(MIN_PHOTO_SIZE, val)

    if free:
        width = _snap(max(MIN_PHOTO_SIZE, mult * abs(dx)))
        height = _snap(max(MIN_PHOTO_SIZE, mult * abs(dy)))
    else:
        raw_w = max(MIN_PHOTO_SIZE, mult * abs(dx), mult * abs(dy) * aspect)
        width = _snap(raw_w)
        height = max(MIN_PHOTO_SIZE, width / aspect)

    if by_center:
        x_lo, x_hi = x0 - 0.5 * width, x0 + 0.5 * width
        y_lo, y_hi = y0 - 0.5 * height, y0 + 0.5 * height
    else:
        xa, xb = x0, x0 + sx * width
        ya, yb = y0, y0 + sy * height
        x_lo, x_hi = (xa, xb) if xa <= xb else (xb, xa)
        y_lo, y_hi = (ya, yb) if ya <= yb else (yb, ya)

    corners = np.array(
        [[x_lo, y_hi], [x_hi, y_hi], [x_hi, y_lo], [x_lo, y_lo]],
        dtype=float,
    )
    return corners, float(x_hi - x_lo), float(y_hi - y_lo)


def _parse_photo_size_values(text: str) -> list[float] | None:
    """Parse one or two positive lengths in metres, allowing spaces inside units (e.g. ``"25 m"``, ``"25 m, 18 m"``)."""
    from .. import cad
    from ..cad import CadInputError

    raw = (text or "").strip()
    if not raw:
        return None
    if _PAIR_SEP_RE.search(raw):
        parts = _PAIR_SEP_RE.split(raw)
        if len(parts) != 2 or not all(parts):
            return None
        try:
            vals = [cad.parse_length(p) for p in parts]
        except CadInputError:
            return None
    else:
        try:
            vals = [cad.parse_length(raw)]
        except CadInputError:
            parts = raw.split()
            if len(parts) != 2:
                return None
            try:
                vals = [cad.parse_length(p) for p in parts]
            except CadInputError:
                return None
    if any((not math.isfinite(v)) or v <= 0.0 for v in vals):
        return None
    return [float(v) for v in vals]


def parse_photo_size_text(text: str, aspect_wh: float) -> tuple[float, float] | None:
    """Parse ``"25"``, ``"25 m"``, ``"25,18"``, or ``"25 m x 18 m"`` into ``(width, height)`` in metres."""
    vals = _parse_photo_size_values(text)
    if not vals:
        return None
    aspect = max(float(aspect_wh), 1e-4)
    if len(vals) == 1:
        w = max(MIN_PHOTO_SIZE, vals[0])
        return w, max(MIN_PHOTO_SIZE, w / aspect)
    return max(MIN_PHOTO_SIZE, vals[0]), max(MIN_PHOTO_SIZE, vals[1])


def _ray_plane(o, d, point, normal, min_cos: float = 1e-4) -> np.ndarray | None:
    n = _unit(normal)
    denom = float(np.dot(d, n))
    if abs(denom) < min_cos:
        return None
    t = float(np.dot(np.asarray(point, float) - np.asarray(o, float), n)) / denom
    if t < 0.0:
        return None
    return np.asarray(o, float) + t * np.asarray(d, float)


# =========================================================================== MainWindow mixin
class PhotoGrips:
    """Direct on-canvas resize/rotate handles for ground photos and SketchUp-style 2-click placement."""

    def _init_photo_grips(self):
        self._photo_grip_props: list = []
        self._photo_grip_key = None
        self._photo_grip_mid: int | None = None
        self._photo_grip_last: dict | None = None
        self._photo_place: dict | None = None
        self._photo_place_actors: list[str] = []
        self._photo_place_eat_release: bool = False

    def _selected_photo_ground(self):
        """Return the single selected flat ground photo (unlocked or locked), or None."""
        if getattr(self, "is_presenting", False) or getattr(self, "_photo_place", None) is not None:
            return None
        if self.click_mode not in ("select", "movebld"):
            return None
        if self._selected_building_ids():
            return None
        mids = getattr(self, "selected_models", set())
        if len(mids) != 1:
            return None
        mid = next(iter(mids))
        if mid in getattr(self, "hidden_models", set()):
            return None
        if hasattr(self.project, "hidden_items"):
            _, hidden_m = self.project.hidden_items()
            if mid in set(hidden_m):
                return None
        m = self.project.model(mid)
        return m if is_photo_ground(m) else None

    def _model_selection_changed(self):
        super()._model_selection_changed()
        self.render_photo_grips()

    def _photo_is_locked(self, mid: int) -> bool:
        if not hasattr(self.project, "locked_items"):
            return False
        _, locked_m = self.project.locked_items()
        return mid in set(locked_m)

    def _photo_modifiers(self) -> tuple[bool, bool]:
        """Return ``(ctrl_held, shift_held)`` from interactor / Qt modifiers."""
        ctrl = shift = False
        try:
            iren = self.plotter.iren.interactor
            ctrl = bool(iren.GetControlKey())
            shift = bool(iren.GetShiftKey())
        except AttributeError:
            pass
        mods = QtWidgets.QApplication.keyboardModifiers()
        ctrl = ctrl or bool(mods & Qt.ControlModifier)
        shift = shift or bool(mods & Qt.ShiftModifier)
        return ctrl, shift

    def _clear_photo_grips(self, *, reset_cursor: bool = True):
        had = getattr(self, "_photo_grip_key", None) is not None or bool(getattr(self, "_photo_grip_props", None))
        for prop in getattr(self, "_photo_grip_props", []):
            try:
                self.plotter.renderer.RemoveViewProp(prop)
            except Exception:
                pass
        self._photo_grip_props = []
        self._photo_grip_key = None
        self._photo_grip_mid = None
        if reset_cursor and had and getattr(self, "_handles_key", None) is None and getattr(self, "_drag", None) is None:
            try:
                it = self.plotter.interactor
                if it.cursor().shape() in _GRIP_CURSORS:
                    it.unsetCursor()
            except Exception:
                pass

    def _photo_grips_world(self, m) -> list[np.ndarray]:
        corners = photo_world_corners(m)
        return photo_grip_points(corners)

    def _photo_grips_screen(self, m) -> list[np.ndarray]:
        from ..gui import _world_to_display

        return [np.array(_world_to_display(self.plotter, p), float) for p in self._photo_grips_world(m)]

    def render_photo_grips(self, render: bool = True):
        """Draw crisp 2D screen-space corner, side, and rotate handles on a single selected ground photo."""
        import pyvista as pv

        from .. import _vtk as vtk
        from ..gui import lines_mesh
        from . import theme as th

        m = self._selected_photo_ground()
        key = None
        if m is not None and not self._photo_is_locked(m.id):
            c = photo_world_corners(m)
            key = (m.id, tuple(np.round(c.ravel(), 4)), self.click_mode, self.theme_name)
        if key == getattr(self, "_photo_grip_key", None):
            return
        self._clear_photo_grips(reset_cursor=(key is None))
        self._photo_grip_key = key
        self._photo_grip_mid = None if m is None or key is None else m.id
        if key is not None and m is not None:
            grips = self._photo_grips_world(m)
            corners = np.array(grips[:4], float)
            rot = grips[ROTATE_GRIP]
            top = 0.5 * (corners[0] + corners[1])
            accent = QtGui.QColor(th.palette(self.theme_name)["accent"]).getRgbF()[:3]
            pts = pv.PolyData(np.array(grips, float))
            outline = lines_mesh([np.vstack([corners, corners[:1]]), np.array([top, rot])])
            for layer, (poly, rgb, size) in enumerate(((outline, accent, 1), (pts, accent, 13), (pts, (1, 1, 1), 8))):
                where = vtk.vtkCoordinate()
                where.SetCoordinateSystemToWorld()
                mapper = vtk.vtkPolyDataMapper2D()
                mapper.SetInputData(poly)
                mapper.SetTransformCoordinate(where)
                actor = vtk.vtkActor2D()
                actor.SetMapper(mapper)
                actor.SetLayerNumber(layer)
                prop = actor.GetProperty()
                prop.SetColor(*rgb)
                prop.SetPointSize(size)
                prop.SetLineWidth(2)
                self.plotter.renderer.AddViewProp(actor)
                self._photo_grip_props.append(actor)
        if render:
            self.plotter.render()

    def _photo_grip_at(self, x: float, y: float) -> int | None:
        """Return grip index 0..8 under display point (x, y), or None."""
        m = self._selected_photo_ground()
        if m is None or getattr(self, "_photo_grip_key", None) is None:
            return None
        if self._view_at(x, y) is not self.main_view or self._in_plan(x, y):
            return None
        dpr = 1.0
        try:
            dpr = float(self.plotter.interactor.devicePixelRatioF())
        except Exception:
            pass
        tol = GRIP_PICK_PX * dpr
        pts = self._photo_grips_screen(m)
        sides = {5: (0, 1), 6: (1, 2), 7: (2, 3), 8: (3, 0)}
        best = None
        for i, p in enumerate(pts):
            if i in sides:
                a, b = sides[i]
                if float(np.linalg.norm(pts[a] - pts[b])) < 2.5 * tol:
                    continue
            dist = math.hypot(float(p[0]) - x, float(p[1]) - y)
            if dist <= tol and (best is None or dist < best[0]):
                best = (dist, i)
        return None if best is None else best[1]

    def _photo_grip_cursor(self, x: float, y: float) -> bool:
        """Update the viewport cursor when hovering over a ground photo handle. Returns True if over a handle."""
        i = self._photo_grip_at(x, y)
        it = self.plotter.interactor
        if i is None:
            if getattr(self, "_handles_key", None) is None and it.cursor().shape() in _GRIP_CURSORS:
                it.unsetCursor()
            return False
        if i == ROTATE_GRIP:
            it.setCursor(Qt.PointingHandCursor)
            return True
        m = self._selected_photo_ground()
        if m is None:
            return False
        pts = self._photo_grips_screen(m)
        mid = 0.5 * (pts[0] + pts[2])
        d = pts[i] - mid
        a = math.degrees(math.atan2(float(d[1]), float(d[0]))) % 180.0
        shape = (
            Qt.SizeHorCursor
            if a < 22.5 or a >= 157.5
            else Qt.SizeBDiagCursor
            if a < 67.5
            else Qt.SizeVerCursor
            if a < 112.5
            else Qt.SizeFDiagCursor
        )
        it.setCursor(shape)
        return True

    def _begin_photo_grip_drag(self, x: float, y: float) -> bool:
        """Intercept a press on any ground-photo grip in Select or Move mode (no tool switching)."""
        i = self._photo_grip_at(x, y)
        if i is None:
            return False
        m = self._selected_photo_ground()
        if m is None:
            return False
        if self._photo_is_locked(m.id):
            self.statusBar().showMessage("That photo is on a locked layer: unlock it to resize or turn it")
            return False
        corners = photo_world_corners(m)
        c0, u_hat, v_hat, n_hat, w0, h0 = _photo_frame(corners)
        o, ray = self._display_ray(x, y)
        hit_p = _ray_plane(o, ray, c0, n_hat)
        a0 = 0.0
        if hit_p is not None:
            rel = hit_p - c0
            a0 = math.atan2(float(np.dot(rel, v_hat)), float(np.dot(rel, u_hat)))
        self._drag = {
            "kind": "photo_grip",
            "mid": m.id,
            "handle": i,
            "press": (x, y),
            "started": False,
            "base_matrix": np.array(m.matrix, float),
            "local_verts": np.array(m.parts[0].vertices, float),
            "center": c0,
            "u_hat": u_hat,
            "v_hat": v_hat,
            "n_hat": n_hat,
            "w0": w0,
            "h0": h0,
            "a0": a0,
            "angle": 0.0,
            "width": w0,
            "height": h0,
            "by_center": False,
        }
        return True

    def _photo_grip_drag_to(self, x: float, y: float):
        from .redraw import one_redraw

        d = self._drag
        if not d.get("started", False):
            px, py = d["press"]
            if abs(x - px) + abs(y - py) <= DRAG_START_PX:
                return
            self.project.checkpoint()
            d["started"] = True
        m = self.project.model(d["mid"])
        if m is None or not is_photo_ground(m):
            return
        o, ray = self._display_ray(x, y)
        p = _ray_plane(o, ray, d["center"], d["n_hat"])
        if p is None:
            return
        ctrl, shift = self._photo_modifiers()
        step = self._snap_step()
        if d["handle"] == ROTATE_GRIP:
            rel = p - d["center"]
            a = math.degrees(math.atan2(float(np.dot(rel, d["v_hat"])), float(np.dot(rel, d["u_hat"]))) - d["a0"])
            a = (a + 180.0) % 360.0 - 180.0
            if step and not shift:
                a = round(a / 15.0) * 15.0
            m.matrix = rotate_photo_matrix(d["base_matrix"], d["local_verts"], a)
            d["angle"] = a
            msg = f"Turned photo {a:.1f}° · release to finish (Ctrl+Z to undo)"
        else:
            d["by_center"] = ctrl
            mat, nw, nh = resize_photo_matrix(
                d["base_matrix"],
                d["local_verts"],
                d["handle"],
                p,
                free=shift,
                by_center=ctrl,
                snap_step=step,
            )
            m.matrix = mat
            d["width"], d["height"] = nw, nh
            su, sv = _GRIP_SIGNS[d["handle"]]
            if su != 0 and sv != 0:
                mode_note = "free stretch" if shift else "aspect locked"
                anchor_note = "from centre" if ctrl else "opposite corner anchored"
            else:
                mode_note = "width stretch" if su != 0 else "height stretch"
                anchor_note = "from centre" if ctrl else "opposite side anchored"
            msg = f"Photo size {nw:.2f} m × {nh:.2f} m ({mode_note}, {anchor_note}) · type width or W,H to make exact"
        with one_redraw(self):
            self.render_model()
            self.render_photo_grips(render=False)
        self.statusBar().showMessage(msg)

    def _photo_grip_drag_end(self, d):
        if not d.get("started", False):
            return
        m = self.project.model(d["mid"])
        if d["handle"] == ROTATE_GRIP:
            self._photo_grip_last = None
        elif m is not None and is_photo_ground(m):
            self._photo_grip_last = {
                "mid": m.id,
                "handle": d["handle"],
                "base_matrix": np.array(d["base_matrix"], float),
                "local_verts": np.array(d["local_verts"], float),
                "w0": float(d["w0"]),
                "h0": float(d["h0"]),
                "aspect": d["w0"] / max(d["h0"], 1e-6),
                "by_center": bool(d.get("by_center", False)),
                "top": self.project._undo[-1] if self.project._undo else None,
            }
        self._last_drag = None
        self._after_model_change()
        self.selected_models = {d["mid"]}
        self._model_selection_changed()
        if d["handle"] == ROTATE_GRIP:
            self.statusBar().showMessage(f"Turned photo {d['angle']:.1f}° (Ctrl+Z to undo)")
        else:
            self.statusBar().showMessage(
                f"Resized photo to {d['width']:.2f} m × {d['height']:.2f} m · type width or W,H to make exact (Ctrl+Z to undo)"
            )

    def _photo_grip_cancel_active_drag(self) -> bool:
        """Restore the photo's pose if Esc is pressed mid-drag."""
        d = getattr(self, "_drag", None)
        if d is None or d.get("kind") != "photo_grip":
            return False
        self._drag = None
        if d.get("started", False):
            m = self.project.model(d["mid"])
            if m is not None:
                m.matrix = np.array(d["base_matrix"], float)
            if self.project._undo:
                self.project._undo.pop()
            self._after_model_change()
            self.selected_models = {d["mid"]}
            self._model_selection_changed()
        self.statusBar().showMessage("Cancelled photo resize")
        return True

    # =========================================================================== SketchUp-style 2-click placement
    def begin_photo_place(self, path: str | Path, image: np.ndarray) -> None:
        """Start interactive 2-click (or drag) ground placement for a non-georeferenced image."""
        self.cancel_photo_place(quiet=True)
        if self.is_presenting:
            self.leave_present()
        if hasattr(self, "_photo_grip_cancel_active_drag"):
            self._photo_grip_cancel_active_drag()
        if hasattr(self, "_grip_cancel") and getattr(self, "_grip", None) is not None:
            self._grip_cancel()
        if hasattr(self, "_cancel_drawing"):
            self._cancel_drawing()
        self._clear_photo_grips()
        img = np.asarray(image)
        h, w = img.shape[:2]
        aspect = float(w) / max(float(h), 1.0)
        self._photo_place = {
            "path": str(path),
            "name": Path(path).stem,
            "image": img,
            "tex": None,
            "aspect": aspect,
            "p0": None,
            "p1": None,
            "press": None,
            "dragged": False,
            "corners": None,
            "width": 0.0,
            "height": 0.0,
        }
        self._hint(
            f"Place '{Path(path).stem}': click first corner on the ground, then move to resize "
            "(Ctrl: from centre · Shift: free stretch · Esc: cancel)"
        )
        self.statusBar().showMessage(
            f"Pick first corner of '{Path(path).stem}' on the ground (click and drag, or click two corners · Esc to cancel)"
        )

    def cancel_photo_place(self, quiet: bool = False) -> bool:
        """Cancel interactive photo placement and clear its live preview actors."""
        had = getattr(self, "_photo_place", None) is not None
        self._photo_place = None
        self._photo_place_eat_release = False
        self._press_pos = None
        self._clear_photo_place_preview()
        if had and not quiet:
            self.statusBar().showMessage("Cancelled image placement")
            self._hint(self.click_mode)
        return had

    def _clear_photo_place_preview(self) -> None:
        for name in (PREVIEW_ACTOR, PREVIEW_FRAME_ACTOR):
            try:
                self.plotter.remove_actor(name, render=False)
            except Exception:
                pass
        if getattr(self, "_photo_place_actors", None):
            self._photo_place_actors = []
            try:
                self.plotter.render()
            except Exception:
                pass

    def _render_photo_place_preview(self, corners_xy: np.ndarray) -> None:
        import pyvista as pv

        from ..gui import lines_mesh
        from . import theme as th

        state = self._photo_place
        if state is None:
            return
        z = float(self.project.ground_z()) + 0.015
        c = np.asarray(corners_xy, float)[:, :2]
        pts = np.column_stack([c, np.full(4, z, float)])
        mesh = pv.PolyData(pts, np.array([3, 0, 3, 2, 3, 0, 2, 1], dtype=np.int64))
        mesh.active_texture_coordinates = np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]], float)
        tex = state.get("tex")
        if tex is None:
            tex = pv.numpy_to_texture(np.ascontiguousarray(state["image"]))
            state["tex"] = tex
        self.plotter.add_mesh(
            mesh,
            texture=tex,
            opacity=0.88,
            pickable=False,
            lighting=False,
            name=PREVIEW_ACTOR,
            reset_camera=False,
            render=False,
        )
        accent = th.palette(self.theme_name)["accent"]
        ring = np.vstack([pts, pts[:1]])
        self.plotter.add_mesh(
            lines_mesh([ring]),
            color=accent,
            line_width=3,
            pickable=False,
            lighting=False,
            name=PREVIEW_FRAME_ACTOR,
            reset_camera=False,
            render=False,
        )
        self._photo_place_actors = [PREVIEW_ACTOR, PREVIEW_FRAME_ACTOR]
        self.plotter.render()

    def _photo_place_default_span(self) -> float:
        sb = self.project.scene_bounds()
        if sb is None:
            return 10.0
        lo, hi = np.asarray(sb[0], float)[:2], np.asarray(sb[1], float)[:2]
        span = float(max(hi - lo))
        return max(2.0, min(span * 0.25, 250.0)) if span > 0 else 10.0

    def _photo_place_ground_xy(self, x: float, y: float) -> np.ndarray | None:
        p = self._ground_point(x, y)
        if p is None:
            return None
        return self._snap_xy(p[:2])

    def _photo_place_press(self, x: float, y: float) -> bool:
        state = getattr(self, "_photo_place", None)
        if state is None:
            return False
        xy = self._photo_place_ground_xy(x, y)
        if xy is None:
            self._press_pos = None
            return True
        if state["p0"] is None:
            state["p0"] = xy
            state["press"] = (x, y)
            state["dragged"] = False
            self._photo_place_update_to(xy)
            return True
        # Second click: commit at current cursor position and swallow the matching mouse release
        self._photo_place_update_to(xy)
        self._photo_place_eat_release = True
        self._commit_photo_place()
        return True

    def _photo_place_move(self, x: float, y: float) -> bool:
        state = getattr(self, "_photo_place", None)
        if state is None:
            return False
        xy = self._photo_place_ground_xy(x, y)
        if xy is None:
            return True
        if state["p0"] is None:
            # Stage 1: live ghost following cursor at a convenient preview size
            w = self._photo_place_default_span()
            h = w / max(state["aspect"], 1e-4)
            corners = np.array(
                [
                    [xy[0], xy[1] + h],
                    [xy[0] + w, xy[1] + h],
                    [xy[0] + w, xy[1]],
                    [xy[0], xy[1]],
                ],
                float,
            )
            state["corners"] = corners
            self._render_photo_place_preview(corners)
            return True
        if state.get("press") is not None:
            px, py = state["press"]
            if abs(x - px) + abs(y - py) > PLACE_DRAG_PX:
                state["dragged"] = True
        self._photo_place_update_to(xy)
        return True

    def _photo_place_release(self, x: float, y: float) -> bool:
        if getattr(self, "_photo_place_eat_release", False):
            self._photo_place_eat_release = False
            self._press_pos = None
            return True
        state = getattr(self, "_photo_place", None)
        if state is None:
            return False
        self._press_pos = None
        if state["p0"] is None or state.get("press") is None:
            return True
        dragged = bool(state.get("dragged", False))
        state["press"] = None
        if dragged:
            xy = self._photo_place_ground_xy(x, y)
            if xy is not None:
                self._photo_place_update_to(xy)
            self._commit_photo_place()
        return True

    def _photo_place_update_to(self, xy: np.ndarray) -> None:
        state = self._photo_place
        if state is None or state["p0"] is None:
            return
        ctrl, shift = self._photo_modifiers()
        corners, w, h = corners_for_placement(
            state["p0"],
            xy,
            state["aspect"],
            free=shift,
            by_center=ctrl,
            snap_step=self._snap_step(),
        )
        state["p1"] = np.asarray(xy, float)[:2]
        state["corners"] = corners
        state["width"] = w
        state["height"] = h
        self._render_photo_place_preview(corners)
        self.statusBar().showMessage(
            f"Pick second corner of '{state['name']}' · Width {w:.2f} m × {h:.2f} m "
            "(Ctrl: from centre · Shift: free stretch · type width e.g. 25)"
        )

    def _commit_photo_place(self):
        state = self._photo_place
        if state is None:
            return None
        corners = state.get("corners")
        if corners is None:
            self.cancel_photo_place()
            return None
        path = state["path"]
        image = state["image"]
        width, height = state["width"], state["height"]
        self._photo_place = None
        self._press_pos = None
        self._clear_photo_place_preview()
        try:
            m = self.project.add_photo_ground(path, local_corners=corners, image=image)
        except ValueError as e:
            self.error(str(e))
            return None
        self._last_drag = None
        self._after_model_change()
        if self.click_mode not in ("select", "movebld"):
            self.set_mode("select")
        if hasattr(self, "_set_selection"):
            self._set_selection(set(), {m.id})
        else:
            if hasattr(self, "bld_list"):
                self.bld_list.clearSelection()
            self.selected_models = {m.id}
            self._model_selection_changed()
        self._photo_grip_last = {
            "mid": m.id,
            "handle": 2,
            "base_matrix": np.array(m.matrix, float),
            "local_verts": np.array(m.parts[0].vertices, float),
            "w0": float(width),
            "h0": float(height),
            "aspect": float(image.shape[1]) / max(float(image.shape[0]), 1.0),
            "by_center": False,
            "top": self.project._undo[-1] if self.project._undo else None,
        }
        msg = (
            f"Placed '{m.name}' ({width:.2f} m × {height:.2f} m) · drag any corner grip to resize, "
            "or drag inside to move (Ctrl+Z to undo)"
        )
        self.statusBar().showMessage(msg)
        self.cmd_bar.log(msg)
        return m

    def _photo_typed(self, text: str) -> bool:
        """Handle exact width or ``W,H`` typed during 2-click placement or right after a photo resize."""
        state = getattr(self, "_photo_place", None)
        if state is not None and state["p0"] is not None:
            parsed = parse_photo_size_text(text, state["aspect"])
            if parsed is None:
                return False
            w, h = parsed
            p0 = state["p0"]
            p1 = state.get("p1")
            sx = 1.0 if p1 is None or p1[0] >= p0[0] else -1.0
            sy = 1.0 if p1 is None or p1[1] >= p0[1] else -1.0
            ctrl, _shift = self._photo_modifiers()
            if ctrl:
                x_lo, x_hi = p0[0] - 0.5 * w, p0[0] + 0.5 * w
                y_lo, y_hi = p0[1] - 0.5 * h, p0[1] + 0.5 * h
            else:
                xa, xb = p0[0], p0[0] + sx * w
                ya, yb = p0[1], p0[1] + sy * h
                x_lo, x_hi = (xa, xb) if xa <= xb else (xb, xa)
                y_lo, y_hi = (ya, yb) if ya <= yb else (yb, ya)
            state["corners"] = np.array([[x_lo, y_hi], [x_hi, y_hi], [x_hi, y_lo], [x_lo, y_lo]], float)
            state["width"], state["height"] = w, h
            self._commit_photo_place()
            return True

        last = getattr(self, "_photo_grip_last", None)
        if last is None or self.click_mode not in ("select", "movebld"):
            return False
        top = last.get("top")
        if top is not None and (not self.project._undo or self.project._undo[-1] is not top):
            self._photo_grip_last = None
            return False
        m = self.project.model(last["mid"])
        if m is None or self._selected_photo_ground() is not m or self._photo_is_locked(m.id):
            self._photo_grip_last = None
            return False
        vals = _parse_photo_size_values(text)
        if not vals:
            return False
        aspect = max(float(last["aspect"]), 1e-4)
        if len(vals) == 1:
            v = max(MIN_PHOTO_SIZE, vals[0])
            su, sv = _GRIP_SIGNS.get(last["handle"], (1, 1))
            if su != 0 and sv == 0:
                w, h = v, max(MIN_PHOTO_SIZE, float(last.get("h0", v / aspect)))
            elif su == 0 and sv != 0:
                w, h = max(MIN_PHOTO_SIZE, float(last.get("w0", v * aspect))), v
            else:
                w, h = v, max(MIN_PHOTO_SIZE, v / aspect)
        else:
            w, h = max(MIN_PHOTO_SIZE, vals[0]), max(MIN_PHOTO_SIZE, vals[1])
        self.project.checkpoint()
        last["top"] = self.project._undo[-1] if self.project._undo else None
        m.matrix = set_photo_size_matrix(
            last["base_matrix"],
            last["local_verts"],
            w,
            h,
            handle_idx=last["handle"],
            by_center=last["by_center"],
        )
        self._after_model_change()
        self.selected_models = {m.id}
        self._model_selection_changed()
        self.statusBar().showMessage(f"Photo resized to {w:.2f} m × {h:.2f} m (Ctrl+Z to undo)")
        return True

    def _photo_grips_mode_changed(self, mode: str) -> None:
        if mode not in ("select", "movebld"):
            self._photo_grip_last = None
            self._clear_photo_grips()
        else:
            self.render_photo_grips()
