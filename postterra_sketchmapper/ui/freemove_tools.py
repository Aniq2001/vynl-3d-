"""Free 3D Move (X/Y/Z + 3D surface snapping) and 3D Tilt / Rotate (Pitch / Roll / Yaw + Elevation)
for placed 3D models (Galvanized C-Purlins, Hollow Steel Sections, A-Frame Trusses, cabins, and any ModelObject).

Provides:
* Pure 3D geometry & parsing helpers:
  - :func:`follows_mouse` — what goes up and down with the mouse, and what slides at its height.
  - :func:`free_move_delta` — 3D surface snap, camera-parallel free 3D drag, elevation-preserving horizontal drag,
    and X/Y/Z axis-locked drag (including ``Alt`` vertical drag).
  - :func:`parse_3d_move_text` / :func:`parse_elevation_text` — VCB input for ``dx,dy,dz`` and ``z=height``.
  - :func:`rotation_matrix_3d`, :func:`model_euler_angles`, :func:`rotate_models_3d`,
    :func:`set_model_elevation`, :func:`set_model_angles`, :func:`align_model_to_slope`.
* :class:`FreeMoveBar` — a compact floating frosted-glass bar showing Free 3D toggle, live Z elevation,
  Drop to Ground (Z=0), Pitch X / Roll Y / Yaw Z spinboxes, active tilt axis, quick slope presets
  (0°, 25°, 45°, 67°, 90°), and ±15° tilt nudges.
* :class:`FreeMoveTools` — a MainWindow mixin wiring Free 3D drags, VCB typing, and the floating bar cleanly.
"""
from __future__ import annotations

import math
import re
from typing import Iterable

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import cad, face_make, mapphoto, opening_fit
from ..modeling import line_ray_param, ray_plane_z
from . import glass as gl
from . import theme as th
from .inge_solid import CUT_SOURCE
from .photo_grips import is_only_photo_grounds, is_photo_ground

AXIS_VECTORS: dict[str, tuple[float, float, float]] = {
    "x": (1.0, 0.0, 0.0),
    "y": (0.0, 1.0, 0.0),
    "z": (0.0, 0.0, 1.0),
}
AXIS_ALIASES: dict[str, str] = {
    "x": "x", "red": "x", "pitch": "x",
    "y": "y", "green": "y", "roll": "y",
    "z": "z", "blue": "z", "yaw": "z",
}
AXIS_LABELS: dict[str, str] = {"x": "Pitch X (red)", "y": "Roll Y (green)", "z": "Yaw Z (blue)"}
AXIS_COLORS: dict[str, str] = {"x": "#ef4444", "y": "#22c55e", "z": "#3b82f6"}
SLOPE_PRESETS: tuple[float, ...] = (0.0, 25.0, 45.0, 67.0, 90.0)
BAR_TOP = 12
BAR_GAP = 6

_ELEV_RE = re.compile(r"^\s*z\s*=\s*(.+?)\s*$", re.IGNORECASE)
_BRACKET_PAIRS = (("[", "]"), ("(", ")"), ("<", ">"))


# =========================================================================== pure 3D move math & VCB parsing
def _norm_axis_key(axis_lock: str | None) -> str | None:
    if axis_lock is None:
        return None
    key = AXIS_ALIASES.get(str(axis_lock).strip().lower())
    return key


def _snap(value: float, step: float) -> float:
    return round(value / step) * step if step and step > 0.0 else float(value)


SAME_LEVEL = 0.01  # m: a face drawn on a map photo lies a few mm higher than one beside the photo


def _lies_level(m) -> bool:
    """Has the model no height: a face or lines drawn level, an imported plan? (A cutting plane is put at any height.)"""
    lo, hi = m.bounds()
    return float(hi[2] - lo[2]) < face_make.FLAT and m.source != CUT_SOURCE


def _is_map(m) -> bool:
    """Is the model a photo or a map on the ground?"""
    return is_photo_ground(m) or str(m.source).startswith(mapphoto.SOURCE_PREFIX)


def follows_mouse(prj, bids, mids) -> str:
    """How the things go with the mouse while Free 3D is on (what is locked does not move, so it does not count):

    * ``"ground"``: they slide at the height they are at, as a building does. A building is among them, or a photo or a
      map on the ground and nothing that stands up.
    * ``"level"``: the same, but onto a roof or a block under the mouse. Only what is flat and lies level.
    * ``"3d"``: models: also up and down with the mouse."""
    locked_b, locked_m = prj.locked_items()
    if any(i not in locked_b for i in bids):
        return "ground"
    models = [prj.model(i) for i in mids if i not in locked_m]
    others = [m for m in models if not _is_map(m)]
    if not all(_lies_level(m) for m in others):
        return "3d"
    return "level" if others and len(others) == len(models) else "ground"


def free_move_delta(
    start_pos,
    ray_origin,
    ray_dir,
    view_dir,
    *,
    axis_lock: str | None = None,
    snap_pos=None,
    free_3d: bool = True,
    step: float = 0.0,
) -> np.ndarray:
    """Compute the 3D translation vector ``(dx, dy, dz)`` for a drag starting at *start_pos*.

    * ``axis_lock`` (``"x"`` / ``"y"`` / ``"z"``): constrains motion strictly along that world axis using
      :func:`line_ray_param` (smooth vertical Z lifting for Up-arrow or held ``Alt``).
    * ``free_3d=True`` with ``snap_pos`` (a 3D surface hit on another model/building/truss): snaps directly to
      ``snap_pos - start_pos`` in all 3 dimensions so steel bars lift straight onto truss rafters/beams.
    * ``free_3d=True`` in open space (``snap_pos is None``): intersects the mouse ray with the camera-parallel plane
      passing through *start_pos* (moving mouse up lifts in Z; moving sideways slides in screen space).
    * ``free_3d=False``: keeps the item on the horizontal plane ``z = start_pos[2]`` (preserving its current elevation
      instead of dropping back to ``z = 0``).
    """
    p0 = np.asarray(start_pos, float).ravel()[:3]
    o = np.asarray(ray_origin, float).ravel()[:3]
    d = np.asarray(ray_dir, float).ravel()[:3]
    v = np.asarray(view_dir, float).ravel()[:3]
    d_len = float(np.linalg.norm(d))
    if d_len < 1e-12 or not (np.all(np.isfinite(p0)) and np.all(np.isfinite(o)) and np.all(np.isfinite(d))):
        return np.zeros(3, dtype=float)
    d = d / d_len
    step = float(step or 0.0)

    lock = _norm_axis_key(axis_lock)
    if lock is not None:
        u = np.asarray(AXIS_VECTORS[lock], float)
        t = _snap(line_ray_param(p0, u, o, d), step)
        out = u * t
        return out if np.all(np.isfinite(out)) else np.zeros(3, dtype=float)

    if free_3d:
        if snap_pos is not None:
            sp = np.asarray(snap_pos, float).ravel()[:3]
            if len(sp) == 3 and np.all(np.isfinite(sp)):
                return sp - p0
        v_len = float(np.linalg.norm(v))
        n = (v / v_len) if (v_len >= 1e-12 and np.all(np.isfinite(v))) else d
        denom = float(np.dot(d, n))
        if abs(denom) < 1e-9:
            return np.zeros(3, dtype=float)
        t = float(np.dot(p0 - o, n)) / denom
        if t <= 0.0 or not math.isfinite(t):
            return np.zeros(3, dtype=float)
        delta = (o + t * d) - p0
        if step > 0.0:
            delta = np.array([_snap(c, step) for c in delta], dtype=float)
        return delta if np.all(np.isfinite(delta)) else np.zeros(3, dtype=float)

    # Horizontal plane at z = start_pos[2]: preserves current elevation
    if snap_pos is not None:
        sp = np.asarray(snap_pos, float).ravel()[:3]
        if len(sp) >= 2 and np.all(np.isfinite(sp[:2])):
            return np.array([float(sp[0] - p0[0]), float(sp[1] - p0[1]), 0.0], dtype=float)
    hit = ray_plane_z(o, d, float(p0[2]))
    if hit is None:
        return np.zeros(3, dtype=float)
    dx = _snap(float(hit[0] - p0[0]), step)
    dy = _snap(float(hit[1] - p0[1]), step)
    return np.array([dx, dy, 0.0], dtype=float)


def parse_elevation_text(text: str) -> float | None:
    """Parse ``z=3.2`` (or ``Z = 450mm``, ``z=-0.5``) into an elevation in metres, or ``None``."""
    raw = str(text or "").strip()
    m = _ELEV_RE.match(raw)
    if not m:
        return None
    try:
        z = float(cad.parse_length(m.group(1)))
    except cad.CadInputError:
        return None
    return z if math.isfinite(z) else None


def parse_3d_move_text(text: str) -> tuple[float, float, float] | None:
    """Parse VCB 3D move input: ``dx,dy,dz`` (e.g. ``"0, 0, 2.5"``, ``"1.2, -0.5, 3.0"``, ``"[1, 2, 3]"``)
    or ``z=3.2`` (returned as ``(0.0, 0.0, 3.2)``; use :func:`parse_elevation_text` to distinguish absolute Z).
    Returns ``None`` for invalid strings, single numbers, or 2D pairs."""
    raw = str(text or "").strip()
    if not raw:
        return None
    z_exact = parse_elevation_text(raw)
    if z_exact is not None:
        return (0.0, 0.0, z_exact)
    for left, right in _BRACKET_PAIRS:
        if raw.startswith(left) and raw.endswith(right):
            raw = raw[1:-1].strip()
            break
    if "," not in raw:
        return None
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 3 or any(not p for p in parts):
        return None
    vals: list[float] = []
    for p in parts:
        try:
            v = float(cad.parse_length(p))
        except cad.CadInputError:
            return None
        if not math.isfinite(v):
            return None
        vals.append(v)
    return (vals[0], vals[1], vals[2])


# =========================================================================== 3D model rotation, tilt & elevation
def _as_model_ids(mids) -> list[int]:
    if mids is None:
        return []
    if isinstance(mids, (int, np.integer)):
        return [int(mids)]
    return [int(i) for i in mids]


def _axis_unit(axis) -> np.ndarray:
    if isinstance(axis, str):
        key = AXIS_ALIASES.get(axis.strip().lower())
        if key is None:
            raise ValueError(f"Unknown rotation axis {axis!r}: use 'x', 'y', 'z' or a 3D vector.")
        return np.asarray(AXIS_VECTORS[key], dtype=float)
    vec = np.asarray(axis, dtype=float).ravel()
    if len(vec) != 3 or not np.all(np.isfinite(vec)):
        raise ValueError("Rotation axis must be 'x', 'y', 'z', or a finite 3D vector.")
    length = float(np.linalg.norm(vec))
    if length < 1e-12:
        raise ValueError("Rotation axis vector cannot be zero.")
    return vec / length


def _finite_float(value, what: str) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be a number.") from None
    if not math.isfinite(v):
        raise ValueError(f"{what} must be a finite number.")
    return v


def _cos_sin_deg(angle_deg: float) -> tuple[float, float]:
    """Cosine and sine with exact values on 90-degree multiples."""
    if angle_deg % 90.0 == 0.0:
        return ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))[int(round(angle_deg / 90.0)) % 4]
    rad = math.radians(angle_deg)
    return math.cos(rad), math.sin(rad)


def rotation_matrix_3d(axis, angle_deg: float, origin=(0.0, 0.0, 0.0)) -> np.ndarray:
    """4x4 rigid rotation matrix of *angle_deg* around *axis* (``"x"``/``"y"``/``"z"`` or 3D vector) about *origin*."""
    u = _axis_unit(axis)
    ang = _finite_float(angle_deg, "Angle")
    c, s = _cos_sin_deg(ang)
    ux, uy, uz = float(u[0]), float(u[1]), float(u[2])
    k = np.array([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]], dtype=float)
    r = np.eye(3, dtype=float) + s * k + (1.0 - c) * (k @ k)
    o = np.asarray(origin, dtype=float).ravel()[:3]
    if len(o) != 3 or not np.all(np.isfinite(o)):
        raise ValueError("Rotation origin must be a finite 3D point.")
    m = np.eye(4, dtype=float)
    m[:3, :3] = r
    m[:3, 3] = o - r @ o
    return m


def _euler_matrix(pitch_deg: float, roll_deg: float, yaw_deg: float) -> np.ndarray:
    """3x3 rotation matrix ``Rz(yaw) @ Ry(roll) @ Rx(pitch)``."""
    cx, sx = _cos_sin_deg(pitch_deg)
    cy, sy = _cos_sin_deg(roll_deg)
    cz, sz = _cos_sin_deg(yaw_deg)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=float)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=float)
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    return rz @ ry @ rx


def _extract_rotation_3x3(matrix: np.ndarray) -> np.ndarray:
    """Extract the orthonormal proper rotation part ``R`` (det = +1) from a 4x4 model matrix."""
    m3 = np.asarray(matrix, dtype=float)[:3, :3]
    # Polar decomposition via SVD handles uniform/non-uniform scale and reflections safely
    u, _s, vt = np.linalg.svd(m3)
    r = u @ vt
    if float(np.linalg.det(r)) < 0.0:
        u[:, -1] *= -1.0
        r = u @ vt
    return r


def _wrap_deg(a: float) -> float:
    w = (float(a) + 180.0) % 360.0 - 180.0
    if abs(w) < 1e-9 or abs(abs(w) - 180.0) < 1e-9 and w < 0.0:
        return 0.0 if abs(w) < 1e-9 else 180.0
    return w


def model_euler_angles(model) -> tuple[float, float, float]:
    """Return ``(pitch_x, roll_y, yaw_z)`` in degrees for *model* (a ``ModelObject`` or 4x4 matrix),
    matching ``R = Rz(yaw) @ Ry(roll) @ Rx(pitch)``."""
    mat = model.matrix if hasattr(model, "matrix") else model
    r = _extract_rotation_3x3(mat)
    sy = float(np.clip(-r[2, 0], -1.0, 1.0))
    if abs(sy) < 1.0 - 1e-7:
        roll = math.degrees(math.asin(sy))
        pitch = math.degrees(math.atan2(r[2, 1], r[2, 2]))
        yaw = math.degrees(math.atan2(r[1, 0], r[0, 0]))
    else:
        roll = 90.0 if sy > 0.0 else -90.0
        pitch = 0.0
        yaw = math.degrees(math.atan2(-r[0, 1], r[1, 1]))
    return (_wrap_deg(pitch), _wrap_deg(roll), _wrap_deg(yaw))


def _pose_centre(prj, pose) -> np.ndarray:
    bounds = prj._pose_bounds(pose)
    if bounds is None:
        return np.zeros(3, dtype=float)
    lo, hi = bounds
    return (np.asarray(lo, dtype=float) + np.asarray(hi, dtype=float)) * 0.5


def rotate_models_3d(
    prj,
    mids: Iterable[int] | int,
    axis,
    angle_deg: float,
    origin=None,
    checkpoint: bool = True,
    base=None,
) -> None:
    """Rotate placed ``ModelObject``s around ANY 3D *axis* (``"x"`` Pitch, ``"y"`` Roll, ``"z"`` Yaw, or an arbitrary
    3D vector) about their shared bounding-box centre (or *origin*).

    Updates each model's world ``matrix`` (and owning ``Group.matrix``) without mutating shared ``MeshPart`` local
    vertices, so instanced component copies stay completely independent. Single undo step when *checkpoint* is True.
    """
    m_list = _as_model_ids(mids)
    u = _axis_unit(axis)
    ang = _finite_float(angle_deg, "Angle")
    o = None if origin is None else np.asarray(origin, dtype=float).ravel()[:3]
    if o is not None and (len(o) != 3 or not np.all(np.isfinite(o))):
        raise ValueError("Rotation origin must be a finite 3D point.")

    def make(pose):
        ctr = _pose_centre(prj, pose) if o is None else o
        return rotation_matrix_3d(u, ang, ctr)

    prj._transform_items([], m_list, make, checkpoint, base)


def set_model_elevation(prj, mids: Iterable[int] | int, z_bottom: float, checkpoint: bool = True) -> None:
    """Set the exact bottom Z height (``min_z``) of the selected models (moving them together by ``dz``)."""
    z_target = _finite_float(z_bottom, "Elevation")
    m_list = _as_model_ids(mids)
    _, m_ids = prj._selection([], m_list)
    _, m_ids = prj._unlocked(set(), m_ids)
    if not m_ids:
        return
    base = prj.item_pose([], m_ids)
    bounds = prj._pose_bounds(base)
    if bounds is None:
        return
    dz = z_target - float(bounds[0][2])
    if abs(dz) < 1e-12:
        return
    prj.move_items([], m_ids, 0.0, 0.0, dz, checkpoint=checkpoint, base=base)


def set_model_angles(
    prj,
    mids: Iterable[int] | int,
    *,
    pitch: float | None = None,
    roll: float | None = None,
    yaw: float | None = None,
    origin=None,
    checkpoint: bool = True,
) -> None:
    """Set absolute ``(pitch, roll, yaw)`` angles (degrees) on selected models about their bounding-box centre
    (preserving any angle left as ``None``, preserving scale/mirroring, and never mutating shared local parts)."""
    m_list = _as_model_ids(mids)
    _, m_ids = prj._selection([], m_list)
    _, m_ids = prj._unlocked(set(), m_ids)
    if not m_ids:
        return
    first = next((m for m in prj.models if m.id in m_ids), None)
    if first is None:
        return
    cur_p, cur_r, cur_y = model_euler_angles(first)
    new_p = cur_p if pitch is None else _finite_float(pitch, "Pitch angle")
    new_r = cur_r if roll is None else _finite_float(roll, "Roll angle")
    new_y = cur_y if yaw is None else _finite_float(yaw, "Yaw angle")
    r_cur = _extract_rotation_3x3(first.matrix)
    r_new = _euler_matrix(new_p, new_r, new_y)
    delta_r = r_new @ r_cur.T
    if np.allclose(delta_r, np.eye(3), atol=1e-9):
        return
    o = None if origin is None else np.asarray(origin, dtype=float).ravel()[:3]
    if o is not None and (len(o) != 3 or not np.all(np.isfinite(o))):
        raise ValueError("Rotation origin must be a finite 3D point.")

    def make(pose):
        ctr = _pose_centre(prj, pose) if o is None else o
        a = np.eye(4, dtype=float)
        a[:3, :3] = delta_r
        a[:3, 3] = ctr - delta_r @ ctr
        return a

    prj._transform_items([], m_ids, make, checkpoint, None)


def align_model_to_slope(
    prj,
    mids: Iterable[int] | int,
    slope_deg: float,
    axis: str = "x",
    checkpoint: bool = True,
) -> None:
    """One-click slope helper: tilt selected models to exact *slope_deg* around *axis* (``"x"`` Pitch, ``"y"`` Roll,
    or ``"z"`` Yaw) — e.g. ``25°`` roof pitch or ``67°`` A-frame rafter — keeping the other angles and centre fixed."""
    key = AXIS_ALIASES.get(str(axis).strip().lower())
    if key is None:
        raise ValueError(f"Slope axis must be 'x', 'y', or 'z', got {axis!r}.")
    ang = _finite_float(slope_deg, "Slope angle")
    kwargs = {"pitch": ang} if key == "x" else ({"roll": ang} if key == "y" else {"yaw": ang})
    set_model_angles(prj, mids, checkpoint=checkpoint, **kwargs)


# =========================================================================== Compact Floating Glass Widget
def _vline(parent: QtWidgets.QWidget) -> QtWidgets.QFrame:
    line = QtWidgets.QFrame(parent)
    line.setObjectName("FreeMoveDivider")
    line.setFrameShape(QtWidgets.QFrame.VLine)
    line.setFixedWidth(1)
    line.setFixedHeight(18)
    return line


def _axis_dot(color_hex: str, parent: QtWidgets.QWidget) -> QtWidgets.QLabel:
    dot = QtWidgets.QLabel("●", parent)
    dot.setStyleSheet(f"color: {color_hex}; font-size: 9px; background: transparent; border: none;")
    dot.setFixedWidth(10)
    return dot


class FreeMoveBar(QtWidgets.QWidget):
    """Compact floating frosted-glass bar for Free 3D Move, Z elevation, and 3D Tilt (Pitch / Roll / Yaw)."""

    free3dToggled = QtCore.Signal(bool)
    elevationChanged = QtCore.Signal(float)
    dropToGroundRequested = QtCore.Signal()
    angleChanged = QtCore.Signal(str, float)       # ("x"|"y"|"z", target_deg)
    angleStepped = QtCore.Signal(str, float)       # ("x"|"y"|"z", delta_deg)
    presetSlopeClicked = QtCore.Signal(str, float) # (active_axis, slope_deg)
    resetAnglesRequested = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("FreeMoveBar")
        self.setAttribute(Qt.WA_StyledBackground, False)
        self._glass_attached = False
        self._active_axis = "x"

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(10, 7, 10, 7)
        root.setSpacing(5)

        # ---- Row 1: Free 3D toggle | Z Height | Drop to Ground | Quick tilt presets & ±15°
        row1 = QtWidgets.QHBoxLayout()
        row1.setContentsMargins(0, 0, 0, 0)
        row1.setSpacing(4)

        self.free_3d_btn = QtWidgets.QToolButton(self)
        self.free_3d_btn.setObjectName("FreeMoveToggle")
        self.free_3d_btn.setText("Free 3D")
        self.free_3d_btn.setCheckable(True)
        self.free_3d_btn.setChecked(True)
        self.free_3d_btn.setCursor(Qt.PointingHandCursor)
        self.free_3d_btn.setToolTip(
            "Free 3D Move (X/Y/Z + 3D snap onto rafters & trusses)\n"
            "Off: keep current Z elevation on a horizontal plane"
        )
        self.free_3d_btn.toggled.connect(self.free3dToggled.emit)
        row1.addWidget(self.free_3d_btn)

        row1.addWidget(_vline(self))

        z_lbl = QtWidgets.QLabel("Z", self)
        z_lbl.setObjectName("FreeMoveLabel")
        row1.addWidget(z_lbl)

        self.z_spin = QtWidgets.QDoubleSpinBox(self)
        self.z_spin.setObjectName("FreeMoveSpin")
        self.z_spin.setRange(-500.0, 500.0)
        self.z_spin.setSingleStep(0.1)
        self.z_spin.setDecimals(2)
        self.z_spin.setSuffix(" m")
        self.z_spin.setFixedWidth(78)
        self.z_spin.setKeyboardTracking(False)
        self.z_spin.setToolTip("Bottom Z elevation (m) of the selected model(s) · or type z=3.0")
        self.z_spin.valueChanged.connect(lambda v: self.elevationChanged.emit(float(v)))
        row1.addWidget(self.z_spin)

        self.ground_btn = QtWidgets.QToolButton(self)
        self.ground_btn.setObjectName("FreeMoveChip")
        self.ground_btn.setText("Z=0")
        self.ground_btn.setCursor(Qt.PointingHandCursor)
        self.ground_btn.setToolTip("Drop selected model(s) cleanly to ground (Z = 0.00 m)")
        self.ground_btn.clicked.connect(self.dropToGroundRequested.emit)
        row1.addWidget(self.ground_btn)

        row1.addWidget(_vline(self))

        self.step_minus_btn = QtWidgets.QToolButton(self)
        self.step_minus_btn.setObjectName("FreeMoveChip")
        self.step_minus_btn.setText("-15°")
        self.step_minus_btn.setCursor(Qt.PointingHandCursor)
        self.step_minus_btn.setToolTip("Tilt -15° around the active axis")
        self.step_minus_btn.clicked.connect(lambda: self.angleStepped.emit(self._active_axis, -15.0))
        row1.addWidget(self.step_minus_btn)

        self.step_plus_btn = QtWidgets.QToolButton(self)
        self.step_plus_btn.setObjectName("FreeMoveChip")
        self.step_plus_btn.setText("+15°")
        self.step_plus_btn.setCursor(Qt.PointingHandCursor)
        self.step_plus_btn.setToolTip("Tilt +15° around the active axis")
        self.step_plus_btn.clicked.connect(lambda: self.angleStepped.emit(self._active_axis, 15.0))
        row1.addWidget(self.step_plus_btn)

        self.preset_buttons: dict[float, QtWidgets.QToolButton] = {}
        for deg in SLOPE_PRESETS:
            b = QtWidgets.QToolButton(self)
            b.setObjectName("FreeMovePreset")
            b.setText(f"{int(deg)}°")
            b.setCursor(Qt.PointingHandCursor)
            b.setToolTip(f"Set active tilt axis to {int(deg)}°" + (" (A-frame slope)" if deg == 67.0 else ""))
            b.clicked.connect(lambda _c=False, a=deg: self.presetSlopeClicked.emit(self._active_axis, float(a)))
            row1.addWidget(b)
            self.preset_buttons[deg] = b

        row1.addStretch(1)
        root.addLayout(row1)

        # ---- Row 2: Pitch X | Roll Y | Yaw Z | Active axis selector | Level button
        row2 = QtWidgets.QHBoxLayout()
        row2.setContentsMargins(0, 0, 0, 0)
        row2.setSpacing(4)

        def make_angle_spin(axis: str, title: str, tip: str) -> QtWidgets.QDoubleSpinBox:
            row2.addWidget(_axis_dot(AXIS_COLORS[axis], self))
            lbl = QtWidgets.QLabel(title, self)
            lbl.setObjectName("FreeMoveLabel")
            row2.addWidget(lbl)
            sb = QtWidgets.QDoubleSpinBox(self)
            sb.setObjectName("FreeMoveSpin")
            sb.setRange(-180.0, 180.0)
            sb.setWrapping(True)
            sb.setSingleStep(5.0)
            sb.setDecimals(1)
            sb.setSuffix("°")
            sb.setFixedWidth(70)
            sb.setKeyboardTracking(False)
            sb.setToolTip(tip)
            sb.valueChanged.connect(lambda v, ax=axis: self._on_spin_changed(ax, float(v)))
            row2.addWidget(sb)
            return sb

        self.pitch_spin = make_angle_spin("x", "Pitch X", "Tilt around the red X axis (degrees)")
        self.roll_spin = make_angle_spin("y", "Roll Y", "Tilt around the green Y axis (degrees)")
        self.yaw_spin = make_angle_spin("z", "Yaw Z", "Turn around the blue Z axis (degrees)")

        row2.addWidget(_vline(self))

        self._axis_group = QtWidgets.QButtonGroup(self)
        self._axis_group.setExclusive(True)
        self.axis_buttons: dict[str, QtWidgets.QToolButton] = {}
        for ax, cap in (("x", "X"), ("y", "Y"), ("z", "Z")):
            btn = QtWidgets.QToolButton(self)
            btn.setObjectName(f"FreeMoveAxis_{ax}")
            btn.setText(cap)
            btn.setCheckable(True)
            btn.setChecked(ax == self._active_axis)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setFixedWidth(24)
            btn.setToolTip(f"Apply quick presets & ±15° to {AXIS_LABELS[ax]}")
            btn.clicked.connect(lambda _c=False, a=ax: self.set_active_axis(a))
            self._axis_group.addButton(btn)
            row2.addWidget(btn)
            self.axis_buttons[ax] = btn

        self.reset_btn = QtWidgets.QToolButton(self)
        self.reset_btn.setObjectName("FreeMoveChip")
        self.reset_btn.setText("Level")
        self.reset_btn.setCursor(Qt.PointingHandCursor)
        self.reset_btn.setToolTip("Reset Pitch X and Roll Y to 0° (level horizontally)")
        self.reset_btn.clicked.connect(self.resetAnglesRequested.emit)
        row2.addWidget(self.reset_btn)

        row2.addStretch(1)
        root.addLayout(row2)

        self.apply_theme()
        self.adjustSize()
        self.hide()

    def _on_spin_changed(self, axis: str, value: float) -> None:
        self.set_active_axis(axis)
        self.angleChanged.emit(axis, value)

    def apply_theme(self) -> None:
        """Apply crisp theme-aware styling matching PostTerra SketchMapper's glass cards."""
        if getattr(self, "_applying_theme", False):
            return
        self._applying_theme = True
        try:
            pal = th.palette()
            text = pal["text"]
            muted = pal["muted"]
            accent = pal["accent"]
            on_accent = pal["on_accent"]
            chip = pal["glass_strong"]
            hover = pal["glass_hover"]
            edge = pal["glass_edge"]
            line = pal["glass_line"]
            font_fam = th.active().font_family
            self.setStyleSheet(f"""
                QWidget#FreeMoveBar {{ background: transparent; font-family: "{font_fam}", "Segoe UI", Arial; }}
                QLabel#FreeMoveLabel {{
                    color: {muted}; font-size: 11px; font-weight: 600;
                    background: transparent; border: none; padding: 0 1px;
                }}
                QFrame#FreeMoveDivider {{ background: {line}; border: none; }}
                QDoubleSpinBox#FreeMoveSpin {{
                    background: {chip}; color: {text}; border: 1px solid {line};
                    border-radius: 7px; padding: 2px 4px; font-size: 11px; min-height: 22px;
                }}
                QDoubleSpinBox#FreeMoveSpin:focus {{ border-color: {accent}; }}
                QToolButton#FreeMoveToggle {{
                    background: {chip}; color: {text}; border: 1px solid {edge};
                    border-radius: 8px; padding: 3px 8px; font-size: 11px; font-weight: 600; min-height: 22px;
                }}
                QToolButton#FreeMoveToggle:checked {{
                    background: {accent}; color: {on_accent}; border-color: {accent};
                }}
                QToolButton#FreeMoveToggle:hover {{ border-color: {accent}; }}
                QToolButton#FreeMoveChip, QToolButton#FreeMovePreset {{
                    background: {chip}; color: {text}; border: 1px solid {line};
                    border-radius: 7px; padding: 2px 6px; font-size: 11px; font-weight: 500; min-height: 22px;
                }}
                QToolButton#FreeMoveChip:hover, QToolButton#FreeMovePreset:hover {{
                    background: {hover}; border-color: {accent};
                }}
                QToolButton#FreeMoveAxis_x, QToolButton#FreeMoveAxis_y, QToolButton#FreeMoveAxis_z {{
                    background: {chip}; color: {muted}; border: 1px solid {line};
                    border-radius: 6px; padding: 2px 2px; font-size: 10px; font-weight: 700; min-height: 22px;
                }}
                QToolButton#FreeMoveAxis_x:checked {{
                    background: {AXIS_COLORS['x']}; color: #ffffff; border-color: {AXIS_COLORS['x']};
                }}
                QToolButton#FreeMoveAxis_y:checked {{
                    background: {AXIS_COLORS['y']}; color: #ffffff; border-color: {AXIS_COLORS['y']};
                }}
                QToolButton#FreeMoveAxis_z:checked {{
                    background: {AXIS_COLORS['z']}; color: #ffffff; border-color: {AXIS_COLORS['z']};
                }}
            """)
        finally:
            self._applying_theme = False

    def paintEvent(self, event):
        if not self._glass_attached:
            p = QtGui.QPainter(self)
            try:
                gl.paint_glass(p, QtCore.QRectF(self.rect()), 12.0, None, th.palette())
            finally:
                p.end()
        super().paintEvent(event)

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QtCore.QEvent.PaletteChange and not getattr(self, "_applying_theme", False):
            self.apply_theme()

    # ---- state getters / setters
    def is_free_3d(self) -> bool:
        return bool(self.free_3d_btn.isChecked())

    def set_free_3d(self, on: bool) -> None:
        self.free_3d_btn.blockSignals(True)
        self.free_3d_btn.setChecked(bool(on))
        self.free_3d_btn.blockSignals(False)

    def active_axis(self) -> str:
        return self._active_axis

    def set_active_axis(self, axis: str) -> None:
        key = AXIS_ALIASES.get(str(axis).strip().lower(), "x")
        self._active_axis = key
        btn = self.axis_buttons.get(key)
        if btn is not None and not btn.isChecked():
            btn.blockSignals(True)
            btn.setChecked(True)
            btn.blockSignals(False)

    def set_values(
        self,
        z_bottom: float,
        pitch: float = 0.0,
        roll: float = 0.0,
        yaw: float = 0.0,
        *,
        enabled: bool = True,
    ) -> None:
        """Update spinboxes silently from the current model selection."""
        for sb, val in (
            (self.z_spin, float(z_bottom)),
            (self.pitch_spin, float(pitch)),
            (self.roll_spin, float(roll)),
            (self.yaw_spin, float(yaw)),
        ):
            sb.blockSignals(True)
            sb.setValue(val)
            sb.blockSignals(False)
            sb.setEnabled(enabled)
        for btn in (self.ground_btn, self.step_minus_btn, self.step_plus_btn, self.reset_btn,
                    *self.preset_buttons.values()):
            btn.setEnabled(enabled)


# =========================================================================== MainWindow Mixin
class FreeMoveTools:
    """MainWindow mixin for Free 3D Move (X/Y/Z + 3D snap), 3D Tilt/Rotate, VCB 3D coordinates, and FreeMoveBar."""

    def _init_freemove_tools(self) -> None:
        self._free_3d = True
        self._freemove_bar_pinned = False
        host = self.plotter.interactor.parentWidget() if hasattr(self.plotter, "interactor") else self
        self.freemove_bar = FreeMoveBar(host)
        self.freemove_bar.free3dToggled.connect(self.set_free_3d)
        self.freemove_bar.elevationChanged.connect(self.set_selected_models_elevation)
        self.freemove_bar.dropToGroundRequested.connect(self.drop_selected_models_to_ground)
        self.freemove_bar.angleChanged.connect(self._freemove_set_axis_angle)
        self.freemove_bar.angleStepped.connect(self.rotate_selected_models_3d)
        self.freemove_bar.presetSlopeClicked.connect(self._freemove_apply_slope)
        self.freemove_bar.resetAnglesRequested.connect(self._freemove_reset_angles)
        glass = getattr(self, "glass", None)
        if glass is not None:
            glass.attach(self.freemove_bar, 12, blur_radius=10)
            self.freemove_bar._glass_attached = True

        # Hotkeys: Alt+Shift+3 toggles the floating Free 3D Move & Tilt bar; Shift+F3 toggles Free 3D snap/move
        # (Alt+3 is the Stickers step: a key on two commands works for neither)
        self.freemove_bar_act = QtGui.QAction("3D Move && Tilt Bar", self, checkable=True)
        self.freemove_bar_act.setShortcut(QtGui.QKeySequence("Alt+Shift+3"))
        self.freemove_bar_act.setToolTip("Show or hide the floating 3D Free Move & Tilt bar (Alt+Shift+3)")
        self.freemove_bar_act.triggered.connect(lambda *_: self.toggle_freemove_bar())
        self.addAction(self.freemove_bar_act)

        self.free3d_toggle_act = QtGui.QAction("Free 3D Move", self, checkable=True)
        self.free3d_toggle_act.setChecked(True)
        self.free3d_toggle_act.setShortcut(QtGui.QKeySequence("Shift+F3"))
        self.free3d_toggle_act.setToolTip("Toggle Free 3D Move & 3D surface snapping (Shift+F3)")
        self.free3d_toggle_act.triggered.connect(lambda *_: self.toggle_free_3d())
        self.addAction(self.free3d_toggle_act)

    # ------------------------------------------------------------------ toggles & bar placement
    def is_free_3d(self) -> bool:
        return bool(getattr(self, "_free_3d", True))

    def set_free_3d(self, on: bool) -> None:
        self._free_3d = bool(on)
        bar = getattr(self, "freemove_bar", None)
        if bar is not None:
            bar.set_free_3d(self._free_3d)
        act = getattr(self, "free3d_toggle_act", None)
        if act is not None:
            act.setChecked(self._free_3d)
        if hasattr(self, "statusBar"):
            self.statusBar().showMessage(
                "Free 3D Move ON · drags in X/Y/Z and snaps onto 3D rafters/trusses · hold Alt for vertical Z"
                if self._free_3d else
                "Free 3D Move OFF · drags stay on the item's current horizontal Z elevation"
            )

    def toggle_free_3d(self) -> bool:
        self.set_free_3d(not self.is_free_3d())
        return self._free_3d

    def toggle_freemove_bar(self) -> bool:
        self._freemove_bar_pinned = not getattr(self, "_freemove_bar_pinned", False)
        act = getattr(self, "freemove_bar_act", None)
        if act is not None:
            act.setChecked(self._freemove_bar_pinned)
        self._freemove_bar_update()
        return self._freemove_bar_pinned

    def _freemove_mode_changed(self, _mode: str) -> None:
        self._freemove_bar_update()

    def _model_selection_changed(self) -> None:
        super()._model_selection_changed()
        self._freemove_bar_update()

    def _freemove_selected_models(self) -> list[int]:
        if hasattr(self, "_selection"):
            _bids, mids = self._selection()
            return list(mids)
        return sorted(getattr(self, "selected_models", ()))

    def _freemove_bar_update(self) -> None:
        bar = getattr(self, "freemove_bar", None)
        if bar is None:
            return
        if getattr(self, "is_presenting", False):
            bar.hide()
            return
        mids = self._freemove_selected_models()
        mode = getattr(self, "click_mode", "select")
        pinned = bool(getattr(self, "_freemove_bar_pinned", False))
        show = pinned or (bool(mids) and mode in ("movebld", "rotatebld"))
        if not show:
            bar.hide()
            return
        models = [m for m in getattr(self.project, "models", []) if m.id in set(mids)]
        if models:
            z_min = min(float(m.bounds()[0][2]) for m in models)
            pitch, roll, yaw = model_euler_angles(models[0])
            bar.set_values(z_min, pitch, roll, yaw, enabled=True)
        else:
            bar.set_values(0.0, 0.0, 0.0, 0.0, enabled=False)
        bar.set_free_3d(self.is_free_3d())
        bar.adjustSize()
        bar.show()
        bar.raise_()
        self._place_freemove_bar()

    def _place_freemove_bar(self) -> None:
        bar = getattr(self, "freemove_bar", None)
        if bar is None or not bar.isVisible():
            return
        free = self.free_view_rect() if hasattr(self, "free_view_rect") else QtCore.QRect(0, 0, self.width(), self.height())
        top = free.top() + BAR_TOP
        # Keep clear of any visible top chips (Cut / Roof / Rect)
        for name in ("cut_chips", "roof_chips", "roof_bar", "rect_chips"):
            w = getattr(self, name, None)
            if w is not None and w.isVisible():
                top = max(top, w.geometry().bottom() + BAR_GAP)
        size = bar.sizeHint()
        x = free.left() + max(0, (free.width() - size.width()) // 2)
        bar.setGeometry(x, top, min(size.width(), max(240, free.width() - 16)), size.height())

    # ------------------------------------------------------------------ 3D surface snap & Free 3D drag
    def _freemove_alt_held(self) -> bool:
        try:
            if self.plotter.iren.interactor.GetAltKey():
                return True
        except AttributeError:
            pass
        return bool(QtWidgets.QApplication.keyboardModifiers() & Qt.AltModifier)

    def _freemove_pick_other_surface(self, x: int, y: int, exclude_bids=(), exclude_mids=()) -> np.ndarray | None:
        """Pick a 3D hit point on any model/building/truss under ``(x, y)`` EXCLUDING the moving items."""
        if hasattr(self, "_in_plan") and self._in_plan(x, y):
            return None
        ex_b = {int(i) for i in (exclude_bids or ())}
        ex_m = {int(i) for i in (exclude_mids or ())}
        actors = getattr(self, "model_actors", None) or []
        objs = getattr(self, "model_objs", None) or []
        candidates = []
        by_addr = {}
        for a, obj in zip(actors, objs):
            if a is None:
                continue
            mid = getattr(obj, "model_id", None)
            if mid is not None and int(mid) in ex_m:
                continue
            bids_arr = getattr(obj, "building_ids", None)
            if bids_arr is not None and ex_b and len(bids_arr) and all(int(b) in ex_b for b in np.unique(bids_arr)):
                continue
            candidates.append(a)
            by_addr[a.__this__ if hasattr(a, "__this__") else id(a)] = obj
        live = getattr(self, "_live", None)
        if live is not None and live["bid"] not in ex_b:  # the wall of a door that is dragged (smooth_drag._draw_wall)
            candidates += [a for a in map(self.plotter.actors.get, live["names"]) if a is not None]
        if not candidates or not hasattr(self, "_pick"):
            return None
        hit = self._pick(x, y, candidates)
        if hit is None:
            return None
        actor, cell, pos, _normal = hit
        obj = by_addr.get(actor.__this__ if hasattr(actor, "__this__") else id(actor))
        if obj is not None and ex_b:
            bids_arr = getattr(obj, "building_ids", None)
            if bids_arr is not None and 0 <= cell < len(bids_arr) and int(bids_arr[cell]) in ex_b:
                return None
        return np.asarray(pos, dtype=float)[:3]

    def _freemove_on_wall(self, d: dict, x, y, o, ray, n) -> np.ndarray:
        """Where the point held of something glued to a wall or a sloping roof (normal *n*) goes: it stays under the
        mouse. A drag that began looking down along the wall, or up along the slope, only slides level (a pixel would be
        metres up or down there), and one that began with the wall seen as a line only goes up and down."""
        pos = np.asarray(d["pos"], float)
        side = np.cross(n, (0.0, 0.0, 1.0))
        side = side / max(float(np.linalg.norm(side)), 1e-12)
        up = np.cross(side, n)
        if "one_way" not in d:
            cam = self._renderer_at(x, y).GetActiveCamera()  # of the view the mouse is in
            look = np.asarray(cam.GetDirectionOfProjection() if cam.GetParallelProjection()
                              else pos - np.asarray(cam.GetPosition()), float)
            look = look / max(float(np.linalg.norm(look)), 1e-12)
            sine, along = abs(float(look @ n)), abs(float(look @ side))
            d["one_way"] = ("side" if sine < 0.25 and abs(float(look @ up)) > along else
                            "up" if sine < 0.05 else None)
        if d["one_way"] is not None:
            way = side if d["one_way"] == "side" else up
            at = pos + way * line_ray_param(pos, way, o, ray)
        else:
            at = opening_fit.on_plane(o, ray, pos, n, 0.03)
            if at is None:  # past the horizon: it stays
                return pos + (d.get("last") or (0.0, 0.0, 0.0))
        step = self._snap_step()
        return pos + side * _snap(float((at - pos) @ side), step) + up * _snap(float((at - pos) @ up), step)

    def _freemove_drag_update(self, d: dict, x: int, y: int, o, ray, snap) -> str | None:
        """gui._drag_update hook for ``d['kind'] == 'move'``: true 3D move, 3D snap, Alt vertical drag, and axis locks."""
        step = self._snap_step() if hasattr(self, "_snap_step") else 0.0
        axis_lock = self._move_lock(d) if hasattr(self, "_move_lock") else d.get("lock")
        alt_vertical = False
        base = d.get("base") if isinstance(d.get("base"), dict) else {}
        glue = base.get("glue")  # the wall it slides on; with Alt held it goes off its "wall" (ui/shape_tools.py)
        off_wall = glue is None and base.get("wall") is not None
        if axis_lock is None and base.get("wall") is None and self._freemove_alt_held():
            axis_lock = "z"
            alt_vertical = True

        in_plan = hasattr(self, "_in_plan") and self._in_plan(x, y)
        if "_follows" not in d:  # once a drag
            d["_follows"] = follows_mouse(self.project, d.get("ids", ()), d.get("mids", ()))
        photo_only = is_only_photo_grounds(self.project, d.get("ids", ()), d.get("mids", ()))
        free_3d = d["_follows"] != "ground" and bool(d.get("free_3d", self.is_free_3d()))
        if glue is not None or off_wall:  # (a door made of drawn blocks goes up its wall too)
            free_3d = off_wall or self.is_free_3d()
        free_3d = free_3d and not in_plan and not photo_only
        cam = self.plotter.camera
        view_dir = np.asarray(cam.focal_point, float) - np.asarray(cam.position, float)
        snap_pos = None
        if free_3d and axis_lock is None and glue is not None:
            snap_pos = self._freemove_on_wall(d, x, y, o, ray, glue)
        elif free_3d and axis_lock is None:
            ex_bids = set(d.get("ids", ())) | set(base.get("roofs", ()))
            walls = base.get("walls")  # of a door or a window: it goes on the wall there, not in it
            ex_mids = set(d.get("mids", ())) | (set() if walls is None else walls.hang)
            level = d["_follows"] == "level" and not off_wall
            if level:  # a map or a photo on the ground is open ground
                ex_mids |= {m.id for m in self.project.models if _is_map(m)}
            snap_pos = self._freemove_pick_other_surface(x, y, ex_bids, ex_mids)
            if level and snap_pos is not None and abs(snap_pos[2] - d["pos"][2]) < SAME_LEVEL:
                snap_pos = None  # so is a face beside it, or the floor it lies on
            on_wall = None if walls is None else walls.under(o, ray, snap_pos)
            snap_pos = snap_pos if on_wall is None else on_wall
            free_3d = snap_pos is not None or not level  # over open ground it stays at its height
        infer_res = None
        if not free_3d and axis_lock is None and not photo_only and hasattr(self, "_infer_move_snap"):
            hit = ray_plane_z(o, ray, float(d["pos"][2]))
            if hit is not None:
                ortho = bool(getattr(self, "ortho_on", False))
                dx, dy, infer_res = self._infer_move_snap(
                    d,
                    hit[:2],
                    float(d["pos"][2]),
                    (x, y),
                    allow_axis=not ortho,
                    allow_parallel=not ortho,
                    allow_from_point=not ortho,
                    allow_perp=not ortho,
                )
                dz = 0.0
                if infer_res is None:
                    dx, dy = _snap(dx, step), _snap(dy, step)
                    if ortho:
                        dx, dy = (dx, 0.0) if abs(dx) >= abs(dy) else (0.0, dy)
                if hasattr(self, "_level_slide"):  # flush with a neighbour's wall (ui/level_snap_tools.py)
                    dx, dy = self._level_slide(d, dx, dy, infer_res)
            else:
                if hasattr(self, "_infer_clear"):
                    self._infer_result = None
                    self._infer_clear(render=False)
                dx = dy = dz = 0.0
        else:
            if hasattr(self, "_infer_clear"):
                self._infer_result = None
                if axis_lock is not None:
                    self._infer_lock = None
                self._infer_clear(render=False)
            lock_key = _norm_axis_key(axis_lock)
            if lock_key is not None and not in_plan and hasattr(self, "_level_t"):
                # along one axis: what the cursor points at gives the level (ui/level_snap_tools.py)
                u = np.asarray(AXIS_VECTORS[lock_key], float)
                delta = u * self._level_t(d, o, ray, lambda v: _snap(v, step), direction=u)
            else:
                if d.get("_lvl_kind") is not None and hasattr(self, "_level_hide"):
                    self._level_hide()  # the arrow let go: its dotted line and dot go
                d["_lvl_note"] = d["_lvl_kind"] = None  # not along a line: no level snap
                delta = free_move_delta(
                    d["pos"], o, ray, view_dir,
                    axis_lock=axis_lock,
                    snap_pos=snap_pos,
                    free_3d=free_3d,
                    step=step,
                )
            dx, dy, dz = float(delta[0]), float(delta[1]), float(delta[2])
            if getattr(self, "ortho_on", False) and axis_lock is None and snap_pos is None and not free_3d:
                dx, dy = (dx, 0.0) if abs(dx) >= abs(dy) else (0.0, dy)

        if glue is not None:  # (what is drawn on the way, and a typed distance, go along the wall too)
            dx, dy, dz = (float(c) for c in opening_fit.along((dx, dy, dz), glue))
        blocker = None
        if not photo_only and not (d.get("base") or {}).get("roofs") and hasattr(self, "_overlap_drag_cache"):
            from .. import overlap

            moving, static = self._overlap_drag_cache(d, d["ids"], d.get("mids", []))
            dx, dy, dz, _cl, blocker = overlap.clamp_move_delta(moving, dx, dy, dz, static)

        self.project.move_items(d["ids"], d.get("mids", []), dx, dy, dz, checkpoint=False, base=d["base"])
        d["last"] = (dx, dy, dz)

        if axis_lock is not None and hasattr(self, "_show_lock_line"):
            self._show_lock_line(d["pos"], axis_lock)
        elif hasattr(self, "_clear_lock_line"):
            self._clear_lock_line()

        self._freemove_bar_update()

        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        suffix = ", or 5x or /5 for more copies" if d.get("copy") else ""
        if blocker is not None:
            from .. import overlap

            return f"{overlap.stopped_msg(blocker)} (Δx={dx:+.2f}, Δy={dy:+.2f}, Δz={dz:+.2f} m)"
        if axis_lock is not None:
            why = " (Alt)" if alt_vertical else ""
            return f"Moved {dist:.2f} m along {AXIS_LABELS[axis_lock]}{why} · type distance or dx,dy,dz{suffix}"
        if snap_pos is not None:
            return f"Snapped 3D to ({snap_pos[0]:.2f}, {snap_pos[1]:.2f}, Z={snap_pos[2]:.2f} m) · Δ=({dx:+.2f}, {dy:+.2f}, {dz:+.2f}){suffix}"
        if free_3d:
            return f"Free 3D move {dist:.2f} m (Δx={dx:+.2f}, Δy={dy:+.2f}, Δz={dz:+.2f} m) · type dx,dy,dz or z=height{suffix}"
        if infer_res is not None:
            return f"Moved {math.hypot(dx, dy):.2f} m · {infer_res.label} · type distance or dx,dy,dz{suffix}"
        return f"Moved {math.hypot(dx, dy):.2f} m · type a distance or dx,dy,dz{suffix}"

    # ------------------------------------------------------------------ VCB typed 3D moves & elevations
    def _su_keys_typed(self, text) -> bool:
        if self._freemove_typed(text):
            return True
        return super()._su_keys_typed(text)

    def _freemove_typed(self, text: str) -> bool:
        """Handle ``dx,dy,dz`` (e.g. ``0, 0, 2.5``) and ``z=3.2`` typed into the command/VCB bar."""
        z_exact = parse_elevation_text(text)
        vec = None if z_exact is not None else parse_3d_move_text(text)
        if z_exact is None and vec is None:
            return False

        recent = self._recent_drag() if hasattr(self, "_recent_drag") else None
        prj = self.project
        if z_exact is not None:
            from .. import overlap

            bids, mids = self._selection() if hasattr(self, "_selection") else ([], self._freemove_selected_models())
            if recent is not None and recent.get("kind") == "move":
                bids, mids = recent.get("ids", []), recent.get("mids", [])
            if not mids and not bids:
                return False
            try:
                base = prj.item_pose(bids, mids)
                bounds = prj._pose_bounds(base)
                if bounds is None:
                    return False
                dz = z_exact - float(bounds[0][2])
                clamped_note = None
                if hasattr(self, "_overlap_colliders"):
                    static = self._overlap_colliders(ignore_buildings=bids, ignore_models=mids)
                    moving = overlap.colliders_from_pose(prj, base, bids, mids)
                    static = overlap.let_go(moving, static)
                    _cx, _cy, cdz, clamped, blocker = overlap.clamp_move_delta(moving, 0.0, 0.0, dz, static)
                    if clamped:
                        if abs(cdz) < 1e-4 and abs(dz) >= 1e-4:
                            raise ValueError(f"{overlap.BLOCKED_MSG} ({blocker})" if blocker else overlap.BLOCKED_MSG)
                        dz = cdz
                        z_exact = float(bounds[0][2]) + dz
                        clamped_note = overlap.stopped_msg(blocker) if blocker else overlap.BLOCKED_MSG
                if mids and not bids:
                    set_model_elevation(prj, mids, z_exact, checkpoint=True)
                else:
                    prj.move_items(bids, mids, 0.0, 0.0, dz, checkpoint=True, base=base)
            except ValueError as e:
                if hasattr(self, "cmd_bar"):
                    self.cmd_bar.log(str(e))
                if hasattr(self, "statusBar"):
                    self.statusBar().showMessage(str(e))
                return True
            self._after_model_change()
            msg = (f"{clamped_note} (Z = {z_exact:.2f} m)" if clamped_note
                   else f"Elevation set to Z = {z_exact:.2f} m (Ctrl+Z to undo)")
            if hasattr(self, "cmd_bar"):
                self.cmd_bar.log(msg)
            if hasattr(self, "statusBar"):
                self.statusBar().showMessage(msg)
            return True

        dx, dy, dz = vec
        if recent is not None and recent.get("kind") == "move":
            from .. import overlap

            try:
                if hasattr(self, "_overlap_colliders") and not (recent.get("base") or {}).get("roofs"):
                    rb, rm = recent["ids"], recent.get("mids", [])
                    static = self._overlap_colliders(ignore_buildings=rb, ignore_models=rm)
                    moving = overlap.colliders_from_pose(prj, recent["base"], rb, rm)
                    static = overlap.let_go(moving, static, recent.get("copy"))
                    shifted = [overlap.shift_collider(c, dx, dy, dz) for c in moving]
                    blocker = overlap.first_overlap(shifted, static)
                    if blocker is not None:
                        raise ValueError(f"{overlap.BLOCKED_MSG} ({blocker})")
                prj.move_items(recent["ids"], recent.get("mids", []), dx, dy, dz, checkpoint=False, base=recent["base"])
                recent["last"] = (dx, dy, dz)
            except ValueError as e:
                if hasattr(self, "cmd_bar"):
                    self.cmd_bar.log(str(e))
                if hasattr(self, "statusBar"):
                    self.statusBar().showMessage(str(e))
                return True
            self._after_model_change()
            self._last_drag_undo = len(prj._undo)
        else:
            from .. import overlap

            if getattr(self, "click_mode", "select") not in ("movebld", "select"):
                return False
            bids, mids = self._selection() if hasattr(self, "_selection") else ([], self._freemove_selected_models())
            if not bids and not mids:
                return False
            try:
                if hasattr(self, "_overlap_colliders"):
                    static = self._overlap_colliders(ignore_buildings=bids, ignore_models=mids)
                    moving = overlap.colliders_from_pose(prj, prj.item_pose(bids, mids, holes=False), bids, mids)
                    static = overlap.let_go(moving, static)
                    shifted = [overlap.shift_collider(c, dx, dy, dz) for c in moving]
                    blocker = overlap.first_overlap(shifted, static)
                    if blocker is not None:
                        raise ValueError(f"{overlap.BLOCKED_MSG} ({blocker})")
                prj.move_items(bids, mids, dx, dy, dz, checkpoint=True)
            except ValueError as e:
                if hasattr(self, "cmd_bar"):
                    self.cmd_bar.log(str(e))
                if hasattr(self, "statusBar"):
                    self.statusBar().showMessage(str(e))
                return True
            self._after_model_change()
        msg = f"Moved by ({dx:+.2f}, {dy:+.2f}, {dz:+.2f} m) (Ctrl+Z to undo)"
        if hasattr(self, "cmd_bar"):
            self.cmd_bar.log(msg)
        if hasattr(self, "statusBar"):
            self.statusBar().showMessage(msg)
        return True

    # ------------------------------------------------------------------ bar actions on selected models
    def set_selected_models_elevation(self, z_bottom: float) -> None:
        from .. import overlap

        mids = self._freemove_selected_models()
        if not mids:
            return
        z_target = float(z_bottom)
        clamped_note = None
        if hasattr(self, "_overlap_colliders"):
            base = self.project.item_pose([], mids, holes=False)
            bounds = self.project._pose_bounds(base)
            if bounds is not None:
                dz = z_target - float(bounds[0][2])
                static = self._overlap_colliders(ignore_models=mids)
                moving = overlap.colliders_from_pose(self.project, base, [], mids)
                static = overlap.let_go(moving, static)
                _cx, _cy, cdz, clamped, blocker = overlap.clamp_move_delta(moving, 0.0, 0.0, dz, static)
                if clamped:
                    if abs(cdz) < 1e-4 and abs(dz) >= 1e-4:
                        if hasattr(self, "_overlap_notify_blocked"):
                            self._overlap_notify_blocked(blocker)
                        return
                    z_target = float(bounds[0][2]) + cdz
                    clamped_note = overlap.stopped_msg(blocker) if blocker else overlap.BLOCKED_MSG
        try:
            set_model_elevation(self.project, mids, z_target, checkpoint=True)
        except ValueError as e:
            if hasattr(self, "statusBar"):
                self.statusBar().showMessage(str(e))
            return
        self._after_model_change()
        if hasattr(self, "statusBar"):
            self.statusBar().showMessage(
                f"{clamped_note} (Z = {z_target:.2f} m)" if clamped_note
                else f"Model elevation set to Z = {z_target:.2f} m (Ctrl+Z to undo)"
            )

    def drop_selected_models_to_ground(self) -> None:
        self.set_selected_models_elevation(0.0)

    def rotate_selected_models_3d(self, axis, angle_deg: float) -> None:
        from .. import overlap

        mids = self._freemove_selected_models()
        if not mids:
            return
        prj = self.project
        before = (list(prj._undo), list(prj._redo), prj._rev)
        base = prj.item_pose([], mids, holes=False)
        try:
            rotate_models_3d(prj, mids, axis, float(angle_deg), checkpoint=True)
        except ValueError as e:
            if hasattr(self, "statusBar"):
                self.statusBar().showMessage(str(e))
            return
        if hasattr(self, "_overlap_hidden"):
            ok_ov, _dz_ov, ref_ov = overlap.check_new_items(
                prj, [], mids, allow_stack=False, hidden=self._overlap_hidden(), base=base
            )
            if not ok_ov:
                prj.undo()
                prj._undo[:], prj._redo[:], prj._rev = before
                self._after_model_change()
                if hasattr(self, "_overlap_notify_blocked"):
                    self._overlap_notify_blocked(ref_ov)
                return
        self._after_model_change()
        key = AXIS_ALIASES.get(str(axis).strip().lower(), str(axis))
        label = AXIS_LABELS.get(key, str(axis))
        if hasattr(self, "statusBar"):
            self.statusBar().showMessage(f"Tilted {float(angle_deg):+.1f}° around {label} (Ctrl+Z to undo)")

    def _freemove_set_axis_angle(self, axis: str, angle_deg: float) -> None:
        mids = self._freemove_selected_models()
        if not mids:
            return
        try:
            align_model_to_slope(self.project, mids, float(angle_deg), axis=axis, checkpoint=True)
        except ValueError as e:
            if hasattr(self, "statusBar"):
                self.statusBar().showMessage(str(e))
            return
        self._after_model_change()
        if hasattr(self, "statusBar"):
            self.statusBar().showMessage(
                f"Set {AXIS_LABELS.get(axis, axis)} to {float(angle_deg):.1f}° (Ctrl+Z to undo)"
            )

    def _freemove_apply_slope(self, axis: str, slope_deg: float) -> None:
        self._freemove_set_axis_angle(axis, slope_deg)

    def _freemove_reset_angles(self) -> None:
        mids = self._freemove_selected_models()
        if not mids:
            return
        try:
            set_model_angles(self.project, mids, pitch=0.0, roll=0.0, checkpoint=True)
        except ValueError as e:
            if hasattr(self, "statusBar"):
                self.statusBar().showMessage(str(e))
            return
        self._after_model_change()
        if hasattr(self, "statusBar"):
            self.statusBar().showMessage("Levelled Pitch X and Roll Y to 0° (Ctrl+Z to undo)")
