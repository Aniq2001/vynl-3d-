"""SketchUp-style live line alignment classification (pure geometry, no Qt).

Classifies a 2D or 3D line segment ``start -> end`` against the drawing axes
(Red / Green / Blue, honoring turned drawing axes) and optional reference edge
directions (e.g. angled wall/roof boundary edges or previously drawn segments):

* **On Red Axis (X / turned X)** -> Red ``#ef4444`` (badge ``#b91c1c``)
* **On Green Axis (Y / turned Y)** -> Green ``#22c55e`` (badge ``#15803d``)
* **On Blue Axis (Z / vertical)** -> Blue ``#2563eb`` (badge ``#1d4ed8``)
* **Parallel / Perpendicular to edge** -> Magenta ``#d946ef`` (badge ``#a21caf``)
* **Off-axis (not aligned)** -> Black ``#111827`` (badge ``#374151``)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

OFF_AXIS_COLOR = "#111827"
OFF_AXIS_BADGE_COLOR = "#374151"

ALIGN_COLORS: dict[str, str] = {
    "axis_x": "#ef4444",
    "axis_y": "#22c55e",
    "axis_z": "#2563eb",
    "parallel": "#d946ef",
    "perpendicular": "#d946ef",
    "perp": "#d946ef",
    "off_axis": OFF_AXIS_COLOR,
}

ALIGN_BADGE_COLORS: dict[str, str] = {
    "axis_x": "#b91c1c",
    "axis_y": "#15803d",
    "axis_z": "#1d4ed8",
    "parallel": "#a21caf",
    "perpendicular": "#a21caf",
    "perp": "#a21caf",
    "off_axis": OFF_AXIS_BADGE_COLOR,
}

ALIGN_LABELS: dict[str, str | None] = {
    "axis_x": "On Red Axis",
    "axis_y": "On Green Axis",
    "axis_z": "On Blue Axis",
    "parallel": "Parallel to edge",
    "perpendicular": "Perpendicular to edge",
    "perp": "Perpendicular to edge",
    "off_axis": None,
}

_EXPLICIT_KINDS: dict[str, str] = {
    "axis_x": "axis_x",
    "axis_y": "axis_y",
    "axis_z": "axis_z",
    "parallel": "parallel",
    "perpendicular": "perpendicular",
    "perp": "perpendicular",
}


@dataclass(frozen=True)
class LineAlignment:
    """Visual alignment state for a live drawn preview line segment."""

    aligned: bool
    kind: str
    color: str
    badge_color: str
    label: str | None


_OFF_AXIS = LineAlignment(
    aligned=False,
    kind="off_axis",
    color=OFF_AXIS_COLOR,
    badge_color=OFF_AXIS_BADGE_COLOR,
    label=None,
)


def _as_vec3(pt) -> np.ndarray | None:
    arr = np.asarray(pt, float).ravel()
    if arr.size < 2 or not np.all(np.isfinite(arr[: min(3, arr.size)])):
        return None
    if arr.size == 2:
        return np.array([arr[0], arr[1], 0.0], float)
    return np.array([arr[0], arr[1], arr[2]], float)


def _unit3(vec) -> np.ndarray | None:
    v = _as_vec3(vec)
    if v is None:
        return None
    n = float(np.linalg.norm(v))
    if not math.isfinite(n) or n < 1e-9:
        return None
    return v / n


def _make_alignment(kind: str) -> LineAlignment:
    if kind == "off_axis" or kind not in ALIGN_COLORS:
        return _OFF_AXIS
    canon = _EXPLICIT_KINDS.get(kind, kind)
    return LineAlignment(
        aligned=True,
        kind=canon,
        color=ALIGN_COLORS[canon],
        badge_color=ALIGN_BADGE_COLORS[canon],
        label=ALIGN_LABELS[canon],
    )


def solid_face_edge_dirs(solid, face_idx: int) -> list[np.ndarray]:
    """Return deduplicated 3D unit edge direction vectors for *face_idx* of *solid*."""
    if solid is None or face_idx is None:
        return []
    try:
        loops = solid.faces[face_idx]
        verts = solid.vertices
    except (IndexError, AttributeError, TypeError):
        return []
    dirs: list[np.ndarray] = []
    cos_dup = math.cos(math.radians(0.5))
    for loop in loops:
        n = len(loop)
        if n < 2:
            continue
        for i in range(n):
            a = verts[loop[i]]
            b = verts[loop[(i + 1) % n]]
            u = _unit3(b - a)
            if u is None:
                continue
            if any(abs(float(np.dot(u, prev))) >= cos_dup for prev in dirs):
                continue
            dirs.append(u)
    return dirs


def classify_line_alignment(
    start,
    end,
    *,
    axes_angle: float = 0.0,
    infer_kind: str | None = None,
    ref_dirs=None,
    tol_deg: float = 1.5,
) -> LineAlignment:
    """Classify a 2D or 3D line segment ``start -> end`` into SketchUp-style alignment feedback.

    Honors explicit directional *infer_kind* values first (``axis_x``, ``axis_y``, ``axis_z``,
    ``parallel``, ``perpendicular``, ``perp``), then tests the 3D segment unit vector against
    Red (world/turned X), Green (world/turned Y), Blue (world Z), and optional *ref_dirs*
    (parallel or perpendicular within *tol_deg*). Any unaligned/crooked segment returns
    ``off_axis`` in black (``#111827``).
    """
    if infer_kind is not None:
        mapped = _EXPLICIT_KINDS.get(str(infer_kind).strip().lower())
        if mapped is not None:
            return _make_alignment(mapped)

    p0 = _as_vec3(start)
    p1 = _as_vec3(end)
    if p0 is None or p1 is None:
        return _OFF_AXIS
    u = _unit3(p1 - p0)
    if u is None:
        return _OFF_AXIS

    tol = float(tol_deg) if math.isfinite(tol_deg) and tol_deg >= 0.0 else 1.5
    ang = float(axes_angle) if math.isfinite(axes_angle) else 0.0
    rad = math.radians(ang)
    c, s = math.cos(rad), math.sin(rad)

    axes = (
        ("axis_x", np.array([c, s, 0.0], float)),
        ("axis_y", np.array([-s, c, 0.0], float)),
        ("axis_z", np.array([0.0, 0.0, 1.0], float)),
    )
    best_axis = None  # (err_deg, kind)
    for kind, axis_vec in axes:
        dot = min(1.0, abs(float(np.dot(u, axis_vec))))
        err = math.degrees(math.acos(dot))
        if err <= tol and (best_axis is None or err < best_axis[0]):
            best_axis = (err, kind)
    if best_axis is not None:
        return _make_alignment(best_axis[1])

    if ref_dirs is not None:
        # Accept either a single vector (2D/3D) or an iterable of vectors.
        arr = np.asarray(ref_dirs, dtype=object)
        if arr.ndim == 1 and arr.size in (2, 3) and not isinstance(arr[0], (list, tuple, np.ndarray)):
            candidates = [ref_dirs]
        else:
            candidates = list(ref_dirs)
        best_ref = None  # (round_err, rank, kind)
        for raw_dir in candidates:
            r = _unit3(raw_dir)
            if r is None:
                continue
            dot = min(1.0, abs(float(np.dot(u, r))))
            theta = math.degrees(math.acos(dot))
            if theta <= tol:
                cand = (round(theta, 6), 0, "parallel")
                if best_ref is None or cand[:2] < best_ref[:2]:
                    best_ref = cand
            perp_err = abs(90.0 - theta)
            if perp_err <= tol:
                cand = (round(perp_err, 6), 1, "perpendicular")
                if best_ref is None or cand[:2] < best_ref[:2]:
                    best_ref = cand
        if best_ref is not None:
            return _make_alignment(best_ref[2])

    return _OFF_AXIS
