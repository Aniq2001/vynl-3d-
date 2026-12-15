"""Polar / angled size input, arbitrary-angle editing for drawn face shapes & buildings, and the compact floating
ShapeAngleBar widget.

* **Polar & angled VCB parsers**: ``parse_line_angle("5.2 @35")`` and ``parse_rect_angle("4, 2 @30")`` (also
  ``4x2 @45``, ``4,2,30°``, ``3.5, 60°``, plain ``4,2`` / ``5.2``). Leading ``@`` (AutoCAD relative coords like
  ``@12,8``) and array syntax (``5x`` / ``x5``) are left untouched (return ``None``).
* **Drawn shape measurement & editing**: ``measure_drawn_shape(solid, face_idx)`` computes a drawn shape's oriented
  bounding box in its host face's canonical 2D axes (works on vertical walls, flat roofs, and sloped hip/gable roofs).
  ``edit_drawn_shape(prj, bid, face_idx, width=..., height=..., angle_deg=...)`` resizes along the shape's local axes
  and/or rotates it to any exact angle in one undoable step, healing the host face cleanly.
* **Building dimension & angle editing**: ``measure_building`` / ``edit_building_dimensions`` resizes width, depth,
  height and sets rotation angle in degrees in one undoable step.
* **Floating UI**: ``ShapeAngleBar`` provides Width, Height/Length (and Depth for buildings), Angle spinbox
  (-360°..360°, 0.1° precision), synchronized slider + live visual angle preview, quick angle buttons
  (0° / 15° / 30° / 45° / 60° / 90°), Reset, and Apply; ``add_context_action`` wires it into right-click menus.
"""
from __future__ import annotations

import math
import re
from typing import Callable

import numpy as np
import shapely
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt
from shapely import affinity
from shapely.geometry import Point, Polygon
from shapely.geometry.polygon import orient

from .. import cad, drawnshape
from ..cad import CadInputError
from ..solid import FaceError, Solid, _polygons

QUICK_ANGLES = (0.0, 15.0, 30.0, 45.0, 60.0, 90.0)
_ANGLE_MARK_RE = re.compile(r"(°|deg\b|rad\b|\d\s*d\b|:)", re.IGNORECASE)
_CROSS_SPLIT_RE = re.compile(r"\s*[x×]\s*", re.IGNORECASE)


def _cos_sin(angle_deg: float) -> tuple[float, float]:
    """Cosine and sine of *angle_deg*, exact on 90° multiples."""
    a = float(angle_deg)
    if a % 90.0 == 0.0:
        return [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)][int(round(a / 90.0)) % 4]
    rad = math.radians(a)
    return math.cos(rad), math.sin(rad)


def _norm_axis_angle(angle_deg: float) -> float:
    """Fold a line direction into (-90, 90] degrees."""
    a = ((float(angle_deg) + 90.0) % 180.0) - 90.0
    if a <= -90.0 + 1e-12:
        a += 180.0
    if abs(a) < 1e-9:
        a = 0.0
    return float(a)


def _clean_zero(value: float, tol: float = 1e-9) -> float:
    v = float(value)
    return 0.0 if abs(v) < tol else v


def _safe_length(text: str) -> float | None:
    try:
        v = float(cad.parse_length(text))
    except CadInputError:
        return None
    return v if math.isfinite(v) and v > 0.0 else None


def _safe_angle(text: str) -> float | None:
    try:
        v = float(cad.parse_angle(text))
    except CadInputError:
        return None
    return _clean_zero(v) if math.isfinite(v) else None


# =========================================================================== Polar & angled VCB parsers
def parse_line_angle(text: str) -> tuple[float, float | None] | None:
    """Parse line length with optional angle:

    * ``5.2 @35``, ``3.0 @-22.5``, ``5.2 @35°``, ``5.2 <35`` -> ``(length, angle_deg)``
    * ``5.2, 35°``, ``3.5, 60°``, ``5.2, -15deg`` -> ``(length, angle_deg)``
    * ``5.2`` or ``520cm`` -> ``(length, None)``

    Returns ``None`` for empty/invalid text, non-positive lengths, AutoCAD relative points (leading ``@``),
    or plain 2-value pairs without an angle marker (like ``4,2``).
    """
    raw = (text or "").strip()
    if not raw or raw.startswith("@"):
        return None

    # 1) Explicit "@" or "<" separator: "5.2 @35", "3.0 @-22.5", "5.2<35"
    for sep in ("@", "<"):
        if sep in raw:
            parts = raw.split(sep)
            if len(parts) != 2:
                return None
            left, right = parts[0].strip(), parts[1].strip()
            if not left or not right or any(c in left for c in ",;x×X"):
                return None
            length = _safe_length(left)
            angle = _safe_angle(right)
            if length is None or angle is None:
                return None
            return (length, angle)

    # 2) Comma/semicolon separator with explicit angle suffix: "5.2, 35°", "3.5, 60deg"
    norm = raw.replace(";", ",")
    if "," in norm:
        parts = [p.strip() for p in norm.split(",")]
        if len(parts) != 2 or not parts[0] or not parts[1]:
            return None
        if not _ANGLE_MARK_RE.search(parts[1]):
            return None
        length = _safe_length(parts[0])
        angle = _safe_angle(parts[1])
        if length is None or angle is None:
            return None
        return (length, angle)

    # 3) Plain positive length (reject rectangle "4x2" or array "5x")
    if re.search(r"[x×]", raw, re.IGNORECASE):
        return None
    length = _safe_length(raw)
    if length is None:
        return None
    return (length, None)


def _split_wh(text: str) -> tuple[float, float] | None:
    """Split ``4, 2`` / ``4;2`` / ``4x2`` / ``4 × 2`` into positive ``(width, height)``."""
    raw = text.strip().replace(";", ",")
    if not raw:
        return None
    if "," in raw:
        parts = [p.strip() for p in raw.split(",")]
    else:
        parts = [p.strip() for p in _CROSS_SPLIT_RE.split(raw)]
    if len(parts) != 2 or not parts[0] or not parts[1]:
        return None
    w = _safe_length(parts[0])
    h = _safe_length(parts[1])
    if w is None or h is None:
        return None
    return (w, h)


def parse_rect_angle(text: str) -> tuple[float, float, float | None] | None:
    """Parse rectangle width, height, and optional rotation angle:

    * ``4, 2 @30``, ``4,2 @-22.5°``, ``4x2 @45.5``, ``4 × 2 @45`` -> ``(width, height, angle_deg)``
    * ``4,2,30°``, ``4, 2, 30``, ``4;2;30°`` -> ``(width, height, angle_deg)``
    * ``4,2 <30``, ``4x2 <30`` -> ``(width, height, angle_deg)``
    * ``4,2``, ``4, 2``, ``4x2``, ``4×2`` -> ``(width, height, None)``

    Returns ``None`` for invalid input, non-positive sizes, leading ``@`` (relative point like ``@12,8``),
    or array expressions (``5x`` / ``x5``).
    """
    raw = (text or "").strip()
    if not raw or raw.startswith("@"):
        return None

    # 1) Explicit "@" or "<" angle suffix: "4, 2 @30", "4x2 @45.5"
    for sep in ("@", "<"):
        if sep in raw:
            parts = raw.split(sep)
            if len(parts) != 2:
                return None
            wh = _split_wh(parts[0])
            angle = _safe_angle(parts[1])
            if wh is None or angle is None:
                return None
            return (wh[0], wh[1], angle)

    # 2) Three comma/semicolon-separated values: "4,2,30°", "4, 2, 30"
    norm = raw.replace(";", ",")
    if norm.count(",") == 2:
        parts = [p.strip() for p in norm.split(",")]
        w = _safe_length(parts[0])
        h = _safe_length(parts[1])
        angle = _safe_angle(parts[2])
        if w is None or h is None or angle is None:
            return None
        return (w, h, angle)

    # 3) Plain two-value rectangle: "4,2" or "4x2" (not "5.2, 35°" which has an angle marker!)
    if norm.count(",") == 1:
        parts = [p.strip() for p in norm.split(",")]
        if _ANGLE_MARK_RE.search(parts[1]):
            return None
    wh = _split_wh(raw)
    if wh is None:
        return None
    return (wh[0], wh[1], None)


# =========================================================================== 2D rotated geometry helpers
def rotated_rect_2d(origin, width: float, height: float, angle_deg: float, centred: bool = False) -> np.ndarray:
    """Return exact ``(4, 2)`` CCW corners of a rectangle of size ``(width, height)`` rotated by *angle_deg*
    (counter-clockwise from +X).

    When *centred* is ``False`` (default), *origin* is corner 0 and the sides run along ``+angle_deg`` (width)
    and ``+(angle_deg + 90°)`` (height). When *centred* is ``True``, *origin* is the rectangle's centre.
    """
    w, h = float(width), float(height)
    if not (math.isfinite(w) and math.isfinite(h) and w > 0.0 and h > 0.0):
        raise ValueError("Width and height must be positive finite numbers.")
    o = np.asarray(origin, float).reshape(2)
    c, s = _cos_sin(angle_deg)
    ex = np.array([c, s], dtype=float)
    ey = np.array([-s, c], dtype=float)
    if centred:
        hw, hh = w * 0.5, h * 0.5
        return np.array([
            o - hw * ex - hh * ey,
            o + hw * ex - hh * ey,
            o + hw * ex + hh * ey,
            o - hw * ex + hh * ey,
        ], dtype=float)
    return np.array([
        o,
        o + w * ex,
        o + w * ex + h * ey,
        o + h * ey,
    ], dtype=float)


def line_end_2d(origin, length: float, angle_deg: float) -> np.ndarray:
    """Return the exact ``(2,)`` endpoint *length* away from *origin* at *angle_deg* (CCW from +X)."""
    L = float(length)
    if not math.isfinite(L):
        raise ValueError("Length must be a finite number.")
    o = np.asarray(origin, float).reshape(2)
    c, s = _cos_sin(angle_deg)
    return np.array([o[0] + L * c, o[1] + L * s], dtype=float)


# =========================================================================== Oriented bounding box measurement
def _measure_polygon_2d(poly: Polygon) -> dict:
    """Compute canonical oriented bounding box of a 2D shapely Polygon:
    ``width`` along the axis in ``(-45°, 45°]``, ``height`` perpendicular to it, ``angle_deg``,
    ``center_uv``, and ``corners_uv`` (4, 2) CCW.
    """
    if poly is None or poly.is_empty:
        raise ValueError("Cannot measure an empty polygon.")
    mrr = shapely.minimum_rotated_rectangle(poly)
    if not isinstance(mrr, Polygon) or mrr.is_empty:
        x0, y0, x1, y1 = poly.bounds
        w, h = max(x1 - x0, 1e-6), max(y1 - y0, 1e-6)
        cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        return {
            "width": float(w),
            "height": float(h),
            "angle_deg": 0.0,
            "center_uv": np.array([cx, cy], dtype=float),
            "corners_uv": rotated_rect_2d((cx, cy), w, h, 0.0, centred=True),
        }
    mrr = orient(mrr, 1.0)
    coords = np.asarray(mrr.exterior.coords, float)[:-1]
    if len(coords) < 4:
        x0, y0, x1, y1 = poly.bounds
        w, h = max(x1 - x0, 1e-6), max(y1 - y0, 1e-6)
        cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        return {
            "width": float(w),
            "height": float(h),
            "angle_deg": 0.0,
            "center_uv": np.array([cx, cy], dtype=float),
            "corners_uv": rotated_rect_2d((cx, cy), w, h, 0.0, centred=True),
        }

    e0 = coords[1] - coords[0]
    e1 = coords[2] - coords[1]
    L0 = float(np.hypot(e0[0], e0[1]))
    L1 = float(np.hypot(e1[0], e1[1]))
    a0 = _norm_axis_angle(math.degrees(math.atan2(e0[1], e0[0])))
    a1 = _norm_axis_angle(math.degrees(math.atan2(e1[1], e1[0])))

    # Pick the axis whose canonical direction falls in (-45°, +45°] as the local "width" axis.
    if -45.0 + 1e-9 < a0 <= 45.0 + 1e-9:
        width, height, angle_deg = L0, L1, a0
    elif -45.0 + 1e-9 < a1 <= 45.0 + 1e-9:
        width, height, angle_deg = L1, L0, a1
    else:
        # Tie-breaker near exact ±45°: pick +45°
        if abs(a0 - 45.0) <= abs(a1 - 45.0):
            width, height, angle_deg = L0, L1, a0
        else:
            width, height, angle_deg = L1, L0, a1

    angle_deg = _clean_zero(angle_deg)
    center_uv = np.mean(coords[:4], axis=0)
    corners_uv = rotated_rect_2d(center_uv, max(width, 1e-9), max(height, 1e-9), angle_deg, centred=True)
    return {
        "width": float(width),
        "height": float(height),
        "angle_deg": float(angle_deg),
        "center_uv": center_uv.astype(float),
        "corners_uv": corners_uv,
    }


def measure_drawn_shape(solid: Solid, face_idx: int) -> dict:
    """Measure a drawn shape's oriented bounding box in its parent face's canonical 2D axes ``(u, v)``.

    Works on vertical walls, flat roofs, and sloped hip/gable roofs (where ``u`` runs horizontally along the face
    and ``v`` runs straight up the face/slope).

    Returns a dict containing:
    ``width``, ``height``, ``angle_deg``, ``center_uv``, ``corners_uv``, ``origin_3d``, ``u``, ``v``,
    ``normal``, ``center_3d``, ``area``.
    """
    f = int(face_idx)
    if not 0 <= f < len(solid.faces):
        raise ValueError(f"Face index {f} out of range (0..{len(solid.faces) - 1}).")
    poly, o, u, v = solid.polygon2d(f)
    n = solid.normal(f)
    info = _measure_polygon_2d(poly)
    cx, cy = float(info["center_uv"][0]), float(info["center_uv"][1])
    info.update({
        "origin_3d": np.asarray(o, float).copy(),
        "u": np.asarray(u, float).copy(),
        "v": np.asarray(v, float).copy(),
        "normal": np.asarray(n, float).copy(),
        "center_3d": np.asarray(o, float) + cx * np.asarray(u, float) + cy * np.asarray(v, float),
        "area": float(poly.area),
    })
    return info


# =========================================================================== Edit drawn shape on any face
def transform_drawn_shape(
    s: Solid,
    f: int,
    *,
    width: float | None = None,
    height: float | None = None,
    angle_deg: float | None = None,
    delta=(0.0, 0.0, 0.0),
) -> tuple[Solid, np.ndarray]:
    """Return ``(new_solid, rep_point_3d)`` with drawn shape *f* resized along its local width/height axes
    and/or rotated to *angle_deg* (and optionally shifted by *delta*), healing the host face cleanly.

    Raises ``FaceError`` if *f* is not a flat drawn shape or the edited shape would go off its host face.
    """
    f = int(f)
    hosts = drawnshape.drawn_neighbours(s, f)
    if not hosts:
        raise FaceError(drawnshape.NOT_FLAT)

    info = measure_drawn_shape(s, f)
    o, u, v, n = info["origin_3d"], info["u"], info["v"], info["normal"]
    cur_w, cur_h, cur_a = info["width"], info["height"], info["angle_deg"]

    new_w = cur_w if width is None else float(width)
    new_h = cur_h if height is None else float(height)
    new_a = cur_a if angle_deg is None else float(angle_deg)
    if not (math.isfinite(new_w) and math.isfinite(new_h) and math.isfinite(new_a)):
        raise ValueError("Width, height, and angle must be finite numbers.")
    if new_w < 1e-4 or new_h < 1e-4:
        raise ValueError("Width and height must be positive.")

    def flat(face: int) -> Polygon:
        rings = [np.column_stack([(P - o) @ u, (P - o) @ v]) for P in (s.vertices[loop] for loop in s.faces[face])]
        p = Polygon(rings[0], rings[1:])
        return p if p.is_valid else max(_polygons(p.buffer(0), 1e-12) or [p], key=lambda q: q.area)

    shape = flat(f)
    parts = {g: flat(g) for g in hosts}
    main = max(hosts, key=lambda g: drawnshape._shared_length(s, hosts[g]))
    parts[main] = shapely.union_all([parts[main], shape])
    region = shapely.union_all(list(parts.values()))

    cx, cy = float(info["center_uv"][0]), float(info["center_uv"][1])
    c_pt = Point(cx, cy)

    # Align to local axes -> scale (sx, sy) -> rotate to target angle -> optional translate
    sx = new_w / max(cur_w, 1e-9)
    sy = new_h / max(cur_h, 1e-9)
    moved = shape
    if abs(cur_a) > 1e-12:
        moved = affinity.rotate(moved, -cur_a, origin=c_pt)
    if abs(sx - 1.0) > 1e-12 or abs(sy - 1.0) > 1e-12:
        moved = affinity.scale(moved, xfact=sx, yfact=sy, origin=c_pt)
    if abs(new_a) > 1e-12:
        moved = affinity.rotate(moved, new_a, origin=c_pt)
    d = np.asarray(delta, float).reshape(3)
    if np.any(np.abs(d) > 1e-12):
        moved = affinity.translate(moved, float(d @ u), float(d @ v))

    if not moved.is_valid:
        moved = max(_polygons(moved.buffer(0), 1e-12) or [moved], key=lambda q: q.area)

    out_of = moved.difference(region).area
    if out_of > drawnshape.OFF_FACE:
        raise FaceError(drawnshape.OFF_THE_FACE)
    if out_of > 0.0:
        clipped = _polygons(moved.intersection(region), 1e-12)
        if not clipped:
            raise FaceError(drawnshape.OFF_THE_FACE)
        moved = max(clipped, key=lambda q: q.area)

    V = [s.vertices]
    count = len(s.vertices)

    def loops(p: Polygon) -> list:
        nonlocal count
        p = orient(p, 1.0)
        res = []
        for ring in [p.exterior, *p.interiors]:
            xy = np.asarray(ring.coords)[:-1]
            V.append(o + xy[:, :1] * u + xy[:, 1:2] * v)
            res.append(list(range(count, count + len(xy))))
            count += len(xy)
        return res

    faces = [list(face) for face in s.faces]
    faces[f] = loops(moved)
    extra, gone = [], set()
    for g, p in parts.items():
        rest = _polygons(p.difference(moved), 1e-9)
        if not rest:
            gone.add(g)
            continue
        faces[g] = loops(rest[0])
        extra += [loops(q) for q in rest[1:]]
    faces = [face for k, face in enumerate(faces) if k not in gone] + extra
    out = Solid._cleaned(np.vstack(V), faces)
    if out.zones is None and s.zones:
        out = out.with_zones(s.zones)

    N = out.normals()
    if len(out.faces) and any(
        float(N[k] @ n) < 0.9
        for k in range(len(out.faces))
        if drawnshape._coplanar_point(out, k, o, n)
    ):
        raise FaceError(drawnshape.OFF_THE_FACE)
    if s.is_closed() and not out.is_closed():
        raise FaceError("Keep the edited shape slightly inside the face: it would leave a gap at the edge")

    rep2 = moved.representative_point()
    rep3 = o + float(rep2.x) * u + float(rep2.y) * v
    return out, rep3


def _resolve_piece_face(prj, bid: int, face_idx: int) -> tuple[str, int, np.ndarray]:
    """Resolve *face_idx* (from ``prj.view_solid(bid)``, or directly from ``b.roof.solid`` / ``b.solid``)
    into ``(piece, local_face_idx, normal)`` where ``piece`` is ``"walls"`` or ``"roof"``.
    """
    from ..project import _solid_of

    b = prj.building(int(bid))
    if b is None:
        raise ValueError(f"There is no building #{bid}.")
    f = int(face_idx)
    ws = _solid_of(b)
    s_view = prj.view_solid(int(bid))

    if 0 <= f < len(s_view.faces):
        pt = s_view.centroid(f)
        n = s_view.normal(f)
        if b.roof is not None:
            rs = b.roof.solid
            rf = rs.face_at(pt, n, tol=0.05)
            wf = ws.face_at(pt, n, tol=0.05)
            if rf is not None and drawnshape.is_drawn_shape(rs, rf):
                return "roof", int(rf), rs.normal(int(rf))
            if wf is not None and drawnshape.is_drawn_shape(ws, wf):
                return "walls", int(wf), ws.normal(int(wf))
            if rf is not None and wf is None:
                return "roof", int(rf), rs.normal(int(rf))
            if wf is not None:
                return "walls", int(wf), ws.normal(int(wf))
        else:
            wf = ws.face_at(pt, n, tol=0.05)
            local_f = int(wf) if wf is not None else f
            return "walls", local_f, ws.normal(local_f)

    # Fallback: direct local index into b.roof.solid or walls
    if b.roof is not None and 0 <= f < len(b.roof.solid.faces):
        return "roof", f, b.roof.solid.normal(f)
    if 0 <= f < len(ws.faces):
        return "walls", f, ws.normal(f)
    raise ValueError(f"Face index {f} out of range for building #{bid}.")


def edit_drawn_shape(
    prj,
    bid: int,
    face_idx: int,
    *,
    width: float | None = None,
    height: float | None = None,
    angle_deg: float | None = None,
    checkpoint: bool = True,
) -> int:
    """Resize (width / height along the shape's local axes) and/or rotate a drawn flat shape on any wall,
    flat roof, or sloped roof face to any exact angle in a single undoable step.

    Returns the new face index of the edited shape in ``prj.view_solid(bid)``.
    """
    bid = int(bid)
    piece, local_f, normal = _resolve_piece_face(prj, bid, face_idx)
    if width is None and height is None and angle_deg is None:
        return int(face_idx)

    holder: dict[str, np.ndarray] = {}

    def _apply(s: Solid) -> Solid:
        out, rep3 = transform_drawn_shape(
            s, local_f, width=width, height=height, angle_deg=angle_deg
        )
        holder["rep3"] = rep3
        return out

    if piece == "roof":
        prj.roof_face_edit(bid, _apply, checkpoint=checkpoint)
    else:
        prj._face_edit(bid, _apply, checkpoint=checkpoint)

    s_after = prj.view_solid(bid)
    rep3 = holder["rep3"]
    new_f = s_after.face_at(rep3, normal, tol=0.05)
    if new_f is None:
        raise FaceError("Edited shape could not be located on the face.")
    return int(new_f)


# =========================================================================== Edit building dimensions & angle
def measure_building(prj, bid: int) -> dict:
    """Measure building *bid*'s oriented footprint width, depth, wall height, rotation angle, and center."""
    b = prj.building(int(bid))
    if b is None:
        raise ValueError(f"There is no building #{bid}.")
    obb = _measure_polygon_2d(b.polygon)
    return {
        "width": float(obb["width"]),
        "depth": float(obb["height"]),
        "height": float(b.roof_z - b.base_z),
        "angle_deg": float(obb["angle_deg"]),
        "center_xy": obb["center_uv"].copy(),
        "base_z": float(b.base_z),
    }


def _building_edit_matrix(
    center_xy,
    base_z: float,
    cur_angle: float,
    new_angle: float,
    sx: float,
    sy: float,
    sz: float,
) -> np.ndarray:
    """4×4 vertical-preserving affine transform: align local axes -> scale (sx, sy, sz) -> rotate to new_angle,
    keeping ``(center_xy, base_z)`` fixed on the ground."""
    cx, cy = float(center_xy[0]), float(center_xy[1])
    bz = float(base_z)

    c0, s0 = _cos_sin(-cur_angle)
    r_inv = np.array([[c0, -s0], [s0, c0]], dtype=float)
    c1, s1 = _cos_sin(new_angle)
    r_new = np.array([[c1, -s1], [s1, c1]], dtype=float)
    lin2 = r_new @ np.diag([float(sx), float(sy)]) @ r_inv

    m = np.eye(4, dtype=float)
    m[:2, :2] = lin2
    p2 = np.array([cx, cy], dtype=float)
    m[:2, 3] = p2 - lin2 @ p2
    m[2, 2] = float(sz)
    m[2, 3] = bz * (1.0 - float(sz))
    return m


def edit_building_dimensions(
    prj,
    bid: int,
    *,
    width: float | None = None,
    depth: float | None = None,
    height: float | None = None,
    angle_deg: float | None = None,
    checkpoint: bool = True,
):
    """Edit building *bid*'s exact width, depth, height, and/or rotation angle (degrees) in one undoable step.

    Returns the updated ``Building``.
    """
    bid = int(bid)
    b = prj.building(bid)
    if b is None:
        raise ValueError(f"There is no building #{bid}.")
    if bid in prj.locked_items()[0]:
        raise ValueError(f"Building #{bid} is on a locked layer.")
    if width is None and depth is None and height is None and angle_deg is None:
        return b

    info = measure_building(prj, bid)
    new_w = info["width"] if width is None else float(width)
    new_d = info["depth"] if depth is None else float(depth)
    new_h = info["height"] if height is None else float(height)
    new_a = info["angle_deg"] if angle_deg is None else float(angle_deg)

    if not all(math.isfinite(v) for v in (new_w, new_d, new_h, new_a)):
        raise ValueError("Width, depth, height, and angle must be finite numbers.")
    if new_w < 1e-3 or new_d < 1e-3 or new_h < 1e-3:
        raise ValueError("Width, depth, and height must be positive.")

    sx = new_w / max(info["width"], 1e-9)
    sy = new_d / max(info["depth"], 1e-9)
    sz = new_h / max(info["height"], 1e-9)

    mat = _building_edit_matrix(
        info["center_xy"], info["base_z"], info["angle_deg"], new_a, sx, sy, sz
    )
    prj._transform_items([bid], [], lambda _base: mat, checkpoint=checkpoint, base=None)
    return prj.building(bid)


# =========================================================================== Live angle preview & ShapeAngleBar UI
class _AnglePreviewWidget(QtWidgets.QWidget):
    """Compact live visual indicator showing the shape rotated at the current angle."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(56, 56)
        self._width = 4.0
        self._height = 2.0
        self._angle = 0.0

    def set_shape(self, width: float, height: float, angle_deg: float) -> None:
        self._width = max(float(width), 0.05)
        self._height = max(float(height), 0.05)
        self._angle = float(angle_deg)
        self.update()

    def paintEvent(self, _e):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        r = self.rect().adjusted(3, 3, -3, -3)
        cx, cy = r.center().x(), r.center().y()
        rad = min(r.width(), r.height()) * 0.48

        # Subtle reference circle & crosshairs
        p.setPen(QtGui.QPen(QtGui.QColor("#cbd5e1"), 1.0))
        p.setBrush(QtGui.QColor("#f8fafc"))
        p.drawEllipse(QtCore.QPointF(cx, cy), rad, rad)
        p.setPen(QtGui.QPen(QtGui.QColor("#e2e8f0"), 1.0, Qt.DotLine))
        p.drawLine(QtCore.QPointF(cx - rad, cy), QtCore.QPointF(cx + rad, cy))
        p.drawLine(QtCore.QPointF(cx, cy - rad), QtCore.QPointF(cx, cy + rad))

        # Angle arc from 0° to angle
        norm_a = ((self._angle + 180.0) % 360.0) - 180.0
        if abs(norm_a) > 0.2:
            arc_r = rad * 0.55
            arc_rect = QtCore.QRectF(cx - arc_r, cy - arc_r, 2 * arc_r, 2 * arc_r)
            p.setPen(QtGui.QPen(QtGui.QColor("#3b82f6"), 1.6))
            p.drawArc(arc_rect, 0, int(round(norm_a * 16)))

        # Rotated rectangle preview scaled to fit
        aspect_scale = (rad * 1.35) / max(math.hypot(self._width, self._height), 1e-6)
        rw = max(self._width * aspect_scale, 4.0)
        rh = max(self._height * aspect_scale, 4.0)
        corners = rotated_rect_2d((0.0, 0.0), rw, rh, self._angle, centred=True)
        # Qt Y points down, math Y points up
        poly = QtGui.QPolygonF([QtCore.QPointF(cx + x, cy - y) for x, y in corners])
        p.setPen(QtGui.QPen(QtGui.QColor("#1d4ed8"), 1.6))
        p.setBrush(QtGui.QColor(37, 99, 235, 55))
        p.drawPolygon(poly)

        # Direction tick along local +width axis
        c, s = _cos_sin(self._angle)
        p.setPen(QtGui.QPen(QtGui.QColor("#ef4444"), 1.8))
        p.drawLine(QtCore.QPointF(cx, cy), QtCore.QPointF(cx + c * rad * 0.78, cy - s * rad * 0.78))
        p.end()


_BAR_STYLE = """
QFrame#ShapeAngleBar {
    background-color: rgba(255, 255, 255, 245);
    border: 1px solid #cbd5e1;
    border-radius: 10px;
}
QLabel#ShapeAngleTitle {
    color: #0f172a;
    font-size: 13px;
    font-weight: 700;
}
QLabel#ShapeAngleSubtitle {
    color: #475569;
    font-size: 11px;
}
QLabel#ShapeAngleFieldLabel {
    color: #334155;
    font-size: 11px;
    font-weight: 600;
}
QDoubleSpinBox {
    background: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 5px;
    padding: 3px 6px;
    font-size: 12px;
    color: #0f172a;
}
QDoubleSpinBox:focus {
    border: 1px solid #2563eb;
}
QPushButton#QuickAngleBtn {
    background: #f1f5f9;
    border: 1px solid #cbd5e1;
    border-radius: 5px;
    padding: 3px 7px;
    font-size: 11px;
    font-weight: 600;
    color: #334155;
}
QPushButton#QuickAngleBtn:hover {
    background: #e2e8f0;
    border-color: #94a3b8;
}
QPushButton#QuickAngleBtn[active="true"] {
    background: #dbeafe;
    border-color: #2563eb;
    color: #1d4ed8;
}
QPushButton#ShapeAngleApply {
    background: #2563eb;
    border: 1px solid #1d4ed8;
    border-radius: 6px;
    padding: 5px 14px;
    font-size: 12px;
    font-weight: 600;
    color: #ffffff;
}
QPushButton#ShapeAngleApply:hover {
    background: #1d4ed8;
}
QPushButton#ShapeAngleReset {
    background: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    padding: 5px 10px;
    font-size: 12px;
    color: #334155;
}
QPushButton#ShapeAngleReset:hover {
    background: #f8fafc;
}
QToolButton#ShapeAngleClose {
    border: none;
    border-radius: 4px;
    color: #64748b;
    font-size: 14px;
    font-weight: 700;
    padding: 1px 5px;
}
QToolButton#ShapeAngleClose:hover {
    background: #f1f5f9;
    color: #0f172a;
}
"""


class ShapeAngleBar(QtWidgets.QFrame):
    """Compact floating editor bar for editing a drawn shape's (or building's) exact width, height/length,
    optional depth, and arbitrary rotation angle in degrees.

    Signals:
        valuesChanged(width, height, angle_deg): emitted on any live control change.
        applied(values_dict): emitted when Apply (or Enter) is triggered with
            ``{"width", "height", "depth", "angle_deg"}``.
        cancelled(): emitted when closed or Esc is pressed.
    """

    valuesChanged = QtCore.Signal(float, float, float)
    applied = QtCore.Signal(dict)
    cancelled = QtCore.Signal()

    def __init__(
        self,
        parent=None,
        *,
        width: float = 4.0,
        height: float = 2.0,
        depth: float | None = None,
        angle_deg: float = 0.0,
        title: str = "Edit Size & Angle",
        subtitle: str = "Adjust width, height / length & angle at any degree",
        on_apply: Callable[[dict], None] | None = None,
    ):
        super().__init__(parent)
        self.setObjectName("ShapeAngleBar")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet(_BAR_STYLE)
        self._syncing = False
        self._on_apply = on_apply
        self._initial = {
            "width": float(width),
            "height": float(height),
            "depth": None if depth is None else float(depth),
            "angle_deg": float(angle_deg),
        }

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        # Header
        hdr = QtWidgets.QHBoxLayout()
        hdr.setSpacing(6)
        title_col = QtWidgets.QVBoxLayout()
        title_col.setSpacing(1)
        self.title_label = QtWidgets.QLabel(title)
        self.title_label.setObjectName("ShapeAngleTitle")
        self.subtitle_label = QtWidgets.QLabel(subtitle)
        self.subtitle_label.setObjectName("ShapeAngleSubtitle")
        title_col.addWidget(self.title_label)
        title_col.addWidget(self.subtitle_label)
        hdr.addLayout(title_col, 1)

        self.close_btn = QtWidgets.QToolButton()
        self.close_btn.setObjectName("ShapeAngleClose")
        self.close_btn.setText("×")
        self.close_btn.setToolTip("Close (Esc)")
        self.close_btn.setCursor(Qt.PointingHandCursor)
        self.close_btn.clicked.connect(self._cancel)
        hdr.addWidget(self.close_btn, 0, Qt.AlignTop)
        root.addLayout(hdr)

        # Body: left preview + right controls
        body = QtWidgets.QHBoxLayout()
        body.setSpacing(10)

        self.angle_preview = _AnglePreviewWidget(self)
        body.addWidget(self.angle_preview, 0, Qt.AlignVCenter)

        controls = QtWidgets.QVBoxLayout()
        controls.setSpacing(6)

        # Dimensions row
        dim_row = QtWidgets.QHBoxLayout()
        dim_row.setSpacing(8)

        self.width_spin = self._make_length_spin(width)
        self.height_spin = self._make_length_spin(height)
        self.depth_spin = self._make_length_spin(depth if depth is not None else 4.0)

        self._width_box = self._labeled_field("Width (m)", self.width_spin)
        self._depth_box = self._labeled_field("Depth (m)", self.depth_spin)
        self._height_label = QtWidgets.QLabel("Height / Length (m)" if depth is None else "Height (m)")
        self._height_label.setObjectName("ShapeAngleFieldLabel")
        h_col = QtWidgets.QVBoxLayout()
        h_col.setContentsMargins(0, 0, 0, 0)
        h_col.setSpacing(2)
        h_col.addWidget(self._height_label)
        h_col.addWidget(self.height_spin)
        self._height_box = QtWidgets.QWidget()
        self._height_box.setLayout(h_col)

        dim_row.addWidget(self._width_box, 1)
        dim_row.addWidget(self._depth_box, 1)
        dim_row.addWidget(self._height_box, 1)
        self._depth_box.setVisible(depth is not None)
        controls.addLayout(dim_row)

        # Angle row: spinbox + synchronized slider
        ang_row = QtWidgets.QHBoxLayout()
        ang_row.setSpacing(8)
        ang_lbl = QtWidgets.QLabel("Angle (°)")
        ang_lbl.setObjectName("ShapeAngleFieldLabel")
        ang_row.addWidget(ang_lbl)

        self.angle_spin = QtWidgets.QDoubleSpinBox()
        self.angle_spin.setRange(-360.0, 360.0)
        self.angle_spin.setDecimals(1)
        self.angle_spin.setSingleStep(1.0)
        self.angle_spin.setSuffix("°")
        self.angle_spin.setFixedWidth(86)
        ang_row.addWidget(self.angle_spin)

        self.angle_slider = QtWidgets.QSlider(Qt.Horizontal)
        self.angle_slider.setRange(-1800, 1800)  # -180.0° .. +180.0° in 0.1° steps
        self.angle_slider.setSingleStep(10)
        self.angle_slider.setPageStep(150)
        self.angle_slider.setMinimumWidth(140)
        ang_row.addWidget(self.angle_slider, 1)
        controls.addLayout(ang_row)

        body.addLayout(controls, 1)
        root.addLayout(body)

        # Quick angle buttons
        quick_row = QtWidgets.QHBoxLayout()
        quick_row.setSpacing(4)
        self.quick_angle_buttons: dict[float, QtWidgets.QPushButton] = {}
        for deg in QUICK_ANGLES:
            btn = QtWidgets.QPushButton(f"{int(deg)}°")
            btn.setObjectName("QuickAngleBtn")
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda _checked=False, a=deg: self.set_angle(a))
            quick_row.addWidget(btn)
            self.quick_angle_buttons[deg] = btn
        quick_row.addStretch(1)
        root.addLayout(quick_row)

        # Footer: error/status hint + Reset + Apply
        foot = QtWidgets.QHBoxLayout()
        foot.setSpacing(6)
        self.status_label = QtWidgets.QLabel("")
        self.status_label.setObjectName("ShapeAngleSubtitle")
        foot.addWidget(self.status_label, 1)

        self.reset_btn = QtWidgets.QPushButton("Reset")
        self.reset_btn.setObjectName("ShapeAngleReset")
        self.reset_btn.setCursor(Qt.PointingHandCursor)
        self.reset_btn.clicked.connect(self.reset_values)
        foot.addWidget(self.reset_btn)

        self.apply_btn = QtWidgets.QPushButton("Apply")
        self.apply_btn.setObjectName("ShapeAngleApply")
        self.apply_btn.setCursor(Qt.PointingHandCursor)
        self.apply_btn.setDefault(True)
        self.apply_btn.clicked.connect(self.apply)
        foot.addWidget(self.apply_btn)
        root.addLayout(foot)

        # Connections
        self.width_spin.valueChanged.connect(self._on_dim_changed)
        self.height_spin.valueChanged.connect(self._on_dim_changed)
        self.depth_spin.valueChanged.connect(self._on_dim_changed)
        self.angle_spin.valueChanged.connect(self._on_spin_angle_changed)
        self.angle_slider.valueChanged.connect(self._on_slider_angle_changed)

        self.set_values(width=width, height=height, depth=depth, angle_deg=angle_deg, update_initial=True)
        self.setMinimumWidth(390)
        self.adjustSize()

    @staticmethod
    def _make_length_spin(value: float) -> QtWidgets.QDoubleSpinBox:
        sp = QtWidgets.QDoubleSpinBox()
        sp.setRange(0.05, 500.0)
        sp.setDecimals(2)
        sp.setSingleStep(0.1)
        sp.setSuffix(" m")
        sp.setValue(float(np.clip(value, 0.05, 500.0)))
        return sp

    @staticmethod
    def _labeled_field(label: str, widget: QtWidgets.QWidget) -> QtWidgets.QWidget:
        box = QtWidgets.QWidget()
        col = QtWidgets.QVBoxLayout(box)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(2)
        lbl = QtWidgets.QLabel(label)
        lbl.setObjectName("ShapeAngleFieldLabel")
        col.addWidget(lbl)
        col.addWidget(widget)
        return box

    def values(self) -> dict:
        """Return current ``{"width", "height", "depth", "angle_deg"}``."""
        return {
            "width": float(self.width_spin.value()),
            "height": float(self.height_spin.value()),
            "depth": float(self.depth_spin.value()) if self._depth_box.isVisible() else None,
            "angle_deg": float(self.angle_spin.value()),
        }

    def set_values(
        self,
        *,
        width: float | None = None,
        height: float | None = None,
        depth: float | None = None,
        angle_deg: float | None = None,
        update_initial: bool = False,
    ) -> None:
        self._syncing = True
        try:
            if width is not None:
                self.width_spin.setValue(float(np.clip(width, 0.05, 500.0)))
            if height is not None:
                self.height_spin.setValue(float(np.clip(height, 0.05, 500.0)))
            if depth is not None:
                self._depth_box.setVisible(True)
                self._height_label.setText("Height (m)")
                self.depth_spin.setValue(float(np.clip(depth, 0.05, 500.0)))
            elif update_initial:
                self._depth_box.setVisible(False)
                self._height_label.setText("Height / Length (m)")
            if angle_deg is not None:
                a = float(np.clip(angle_deg, -360.0, 360.0))
                self.angle_spin.setValue(a)
                self._set_slider_for_angle(a)
        finally:
            self._syncing = False
        if update_initial:
            self._initial = self.values()
        self._refresh_visuals()

    def set_angle(self, angle_deg: float) -> None:
        """Set angle in degrees, syncing spinbox, slider, preview, and quick-angle highlight."""
        a = float(np.clip(angle_deg, -360.0, 360.0))
        self.angle_spin.setValue(a)

    def _set_slider_for_angle(self, angle_deg: float) -> None:
        # Fold into [-180, 180] for slider display
        folded = ((float(angle_deg) + 180.0) % 360.0) - 180.0
        if abs(angle_deg - 180.0) < 1e-6:
            folded = 180.0
        elif abs(angle_deg + 180.0) < 1e-6:
            folded = -180.0
        self.angle_slider.setValue(int(round(folded * 10.0)))

    def _refresh_visuals(self) -> None:
        w = float(self.width_spin.value())
        h = float(self.depth_spin.value()) if self._depth_box.isVisible() else float(self.height_spin.value())
        a = float(self.angle_spin.value())
        self.angle_preview.set_shape(w, h, a)
        for deg, btn in self.quick_angle_buttons.items():
            active = abs(a - deg) < 0.05
            if btn.property("active") != active:
                btn.setProperty("active", active)
                btn.style().unpolish(btn)
                btn.style().polish(btn)

    def _emit_live(self) -> None:
        self._refresh_visuals()
        self.status_label.setText("")
        self.valuesChanged.emit(
            float(self.width_spin.value()),
            float(self.height_spin.value()),
            float(self.angle_spin.value()),
        )

    def _on_dim_changed(self, _val: float) -> None:
        if not self._syncing:
            self._emit_live()

    def _on_spin_angle_changed(self, val: float) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            self._set_slider_for_angle(val)
        finally:
            self._syncing = False
        self._emit_live()

    def _on_slider_angle_changed(self, raw: int) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            self.angle_spin.setValue(raw / 10.0)
        finally:
            self._syncing = False
        self._emit_live()

    def reset_values(self) -> None:
        self.set_values(
            width=self._initial["width"],
            height=self._initial["height"],
            depth=self._initial["depth"],
            angle_deg=self._initial["angle_deg"],
        )
        self._emit_live()

    def set_status(self, text: str, error: bool = False) -> None:
        self.status_label.setText(str(text))
        self.status_label.setStyleSheet("color: #dc2626;" if error else "color: #475569;")

    def apply(self) -> None:
        vals = self.values()
        if self._on_apply is not None:
            try:
                self._on_apply(vals)
            except Exception as exc:
                self.set_status(str(exc), error=True)
                return
        self.applied.emit(vals)

    def _cancel(self) -> None:
        self.cancelled.emit()
        self.close()

    def keyPressEvent(self, e: QtGui.QKeyEvent) -> None:
        if e.key() == Qt.Key_Escape:
            self._cancel()
            e.accept()
            return
        if e.key() in (Qt.Key_Return, Qt.Key_Enter):
            self.apply()
            e.accept()
            return
        super().keyPressEvent(e)


# =========================================================================== Context-menu integration helper
def add_context_action(
    menu: QtWidgets.QMenu,
    win,
    *,
    hit: dict | None = None,
    bid: int | None = None,
    face_idx: int | None = None,
) -> QtGui.QAction | None:
    """Add an ``"Edit Size & Angle…"`` action to *menu* when right-clicking a drawn face shape or building.

    Returns the created ``QAction`` or ``None`` if no editable target is available.
    """
    prj = getattr(win, "project", None)
    if prj is None:
        return None

    target_bid = bid
    target_face = face_idx
    if hit is not None and hit.get("bid") is not None and hit.get("mid") is None:
        target_bid = int(hit["bid"])
        if target_face is None and hit.get("pos") is not None and hit.get("normal") is not None:
            try:
                s = prj.view_solid(target_bid)
                f = s.face_at(hit["pos"], hit["normal"], tol=0.1)
                if f is not None and drawnshape.is_drawn_shape(s, f):
                    target_face = int(f)
            except Exception:
                target_face = None

    if target_bid is None:
        sel_fn = getattr(win, "_selected_building_ids", None)
        ids = list(sel_fn()) if callable(sel_fn) else []
        if len(ids) == 1:
            target_bid = int(ids[0])

    if target_bid is None or prj.building(target_bid) is None:
        return None

    label = "Edit Shape Size & Angle…" if target_face is not None else "Edit Size & Angle…"

    def _trigger():
        if hasattr(win, "open_shape_angle_bar"):
            win.open_shape_angle_bar(target_bid, target_face)
            return
        _open_standalone_bar(win, target_bid, target_face)

    return menu.addAction(label, _trigger)


def _open_standalone_bar(win, bid: int, face_idx: int | None) -> ShapeAngleBar:
    """Fallback opener if *win* does not inherit ``FreeRectangles.open_shape_angle_bar``."""
    prj = win.project
    state = {"face_idx": face_idx}
    if face_idx is not None:
        info = measure_drawn_shape(prj.view_solid(bid), face_idx)

        def on_apply(vals):
            state["face_idx"] = edit_drawn_shape(
                prj, bid, state["face_idx"],
                width=vals["width"], height=vals["height"], angle_deg=vals["angle_deg"],
            )
            if hasattr(win, "_after_model_change"):
                win._after_model_change(select=[bid])

        bar = ShapeAngleBar(
            win, width=info["width"], height=info["height"], angle_deg=info["angle_deg"],
            title="Edit Shape Size & Angle", subtitle=f"Face shape on building #{bid}",
            on_apply=on_apply,
        )
    else:
        info = measure_building(prj, bid)

        def on_apply(vals):
            edit_building_dimensions(
                prj, bid,
                width=vals["width"], depth=vals["depth"], height=vals["height"], angle_deg=vals["angle_deg"],
            )
            if hasattr(win, "_after_model_change"):
                win._after_model_change(select=[bid])

        bar = ShapeAngleBar(
            win, width=info["width"], height=info["height"], depth=info["depth"], angle_deg=info["angle_deg"],
            title="Edit Building Size & Angle", subtitle=f"Building #{bid}",
            on_apply=on_apply,
        )
    bar.setWindowFlags(Qt.Tool | Qt.FramelessWindowHint)
    bar.show()
    bar.raise_()
    return bar
