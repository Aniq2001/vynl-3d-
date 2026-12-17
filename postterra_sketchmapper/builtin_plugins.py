"""Built-in SketchUp-Equivalent Extension Pack for PostTerra SketchMapper.

100% offline Python / NumPy / Shapely — zero AI dependencies, zero Qt imports at module load time.
Provides both clean, testable pure-geometry helpers and ``register_builtin_plugins(manager)``
registering 11 SketchUp-equivalent built-in extensions:

1.  ``solid-inspector``   — Solid Inspector (Check Solid / Fix Solid)
2.  ``round-corner``      — RoundCorner & Bevel
3.  ``pipe-and-path``     — Pipe & Copy Along Path
4.  ``curtain-lattice``   — Curtain Wall & Lattice
5.  ``bits-1001``         — 1001bit Architectural Tools (Grid Array, Divide Edges, Louvres, Sunshade, Jali Screen, Roof Rafters, Drop to Ground)
6.  ``cleanup3``          — CleanUp³ — Model Cleanup (Purge, Simplify Collinear, Remove Tiny)
7.  ``selection-toys``    — Selection Toys (Invert, Select Buildings/Models, Deselect Locked)
8.  ``material-takeoff``  — Material Area & Volume Calculator (m² / m³ + CSV export)
9.  ``joint-push-pull``   — Joint Push Pull (Normal Push-Pull, Vector Push-Pull, Shell / Thicken)
10. ``jhs-powerbar``      — JHS Powerbar (Randomize Scale/Rotation, Mirror X/Y/Z, Drop to Terrain, Extrude Along Vector)
11. ``kitchen-interior``  — Kitchen & Interior Designer (Click-to-Change Modular Kitchen, Wardrobe, POP / Cove False Ceiling)
"""
from __future__ import annotations

import csv
import io
import math
import random
from dataclasses import replace
from typing import Iterable

import numpy as np
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

from . import joint_pushpull as jpp
from . import kitchen_interior as ki
from . import quick_ops
from .loaders import MeshPart
from .outlines import FLOOR, ROOF, WALL
from .solid import FaceError, Solid

__all__ = [
    "BUILTIN_VERSION",
    "BUILTIN_AUTHOR",
    "array_grid_selection",
    "divide_building_edges",
    "build_wall_louvres_mesh",
    "build_sunshade_mesh",
    "build_jali_screen_mesh",
    "build_roof_rafters_mesh",
    "drop_selection_to_ground",
    "randomize_selection_transform",
    "mirror_selection",
    "drop_to_surface",
    "extrude_along_vector",
    "run_cleanup3",
    "invert_selection",
    "compute_material_takeoff",
    "format_takeoff_csv",
    "register_builtin_plugins",
]

BUILTIN_VERSION = "1.0.0"
BUILTIN_AUTHOR = "PostTerra Built-in"
LOUVRE_COLOUR = (186, 174, 156)
SUNSHADE_COLOUR = (214, 208, 198)
JALI_COLOUR = (198, 186, 168)
RAFTER_COLOUR = (168, 122, 74)
RIDGE_COLOUR = (150, 105, 62)
PURLIN_COLOUR = (184, 138, 88)


# =========================================================================== pure geometry helpers

def _ring_vertex_count(poly: Polygon) -> int:
    """Count unique vertices across exterior and interior rings of *poly*."""
    n = max(0, len(poly.exterior.coords) - 1)
    for ring in poly.interiors:
        n += max(0, len(ring.coords) - 1)
    return n


def _make_box_mesh(origin: np.ndarray, ax: np.ndarray, ay: np.ndarray, az: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Closed 8-vertex, 12-triangle rectangular prism with guaranteed outward-facing normals.

    Spans ``origin + s*ax + t*ay + u*az`` for ``s, t, u in [0, 1]``.
    """
    ax = np.asarray(ax, dtype=float)
    ay = np.asarray(ay, dtype=float)
    az = np.asarray(az, dtype=float)
    o = np.asarray(origin, dtype=float)
    # Ensure right-handed basis so triangle winding always faces outward.
    if float(np.dot(np.cross(ax, ay), az)) < 0.0:
        o = o + ay
        ay = -ay
    verts = np.array(
        [
            o,
            o + ax,
            o + ax + ay,
            o + ay,
            o + az,
            o + ax + az,
            o + ax + ay + az,
            o + ay + az,
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            # Bottom (-az)
            [0, 3, 2],
            [0, 2, 1],
            # Top (+az)
            [4, 5, 6],
            [4, 6, 7],
            # Front (-ay)
            [0, 1, 5],
            [0, 5, 4],
            # Back (+ay)
            [3, 7, 6],
            [3, 6, 2],
            # Left (-ax)
            [0, 4, 7],
            [0, 7, 3],
            # Right (+ax)
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int64,
    )
    return verts, faces


def array_grid_selection(
    project,
    bids: Iterable[int],
    mids: Iterable[int],
    rows: int,
    cols: int,
    dx: float,
    dy: float,
) -> tuple[list[int], list[int]]:
    """Copy selected buildings and/or models into a ``rows × cols`` rectangular grid spaced by ``(dx, dy)``.

    Skips the ``(0, 0)`` original, records a single ``project.checkpoint()``, and returns
    ``(new_bids, new_mids)``.
    """
    r_cnt = int(rows)
    c_cnt = int(cols)
    if r_cnt < 1 or c_cnt < 1:
        raise ValueError("Rows and columns must each be at least 1.")
    sx = float(dx)
    sy = float(dy)
    if not (math.isfinite(sx) and math.isfinite(sy)):
        raise ValueError("Grid spacing (dx, dy) must be finite numbers.")
    bid_list = [int(i) for i in (bids or ())]
    mid_list = [int(i) for i in (mids or ())]
    if not bid_list and not mid_list:
        raise ValueError("Select at least one building or model first.")
    if r_cnt == 1 and c_cnt == 1:
        return [], []
    new_b, new_m = project.array_items(bid_list, mid_list, r_cnt, c_cnt, sx, sy)
    return [int(i) for i in new_b], [int(i) for i in new_m]


def divide_building_edges(project, bids: Iterable[int], segments: int = 4) -> int:
    """Add ``(segments - 1)`` interior guide points along every exterior edge of each selected building.

    Points are placed at both ``base_z`` and ``base_z + height`` (when ``height > 0``) and appended
    to ``project.guide_points`` in one undo step. Returns the number of guide points added.
    """
    segs = int(segments)
    if segs < 2:
        raise ValueError("Segments must be at least 2.")

    new_points: list[np.ndarray] = []
    seen_bids: set[int] = set()
    for raw_bid in bids or ():
        bid = int(raw_bid)
        if bid in seen_bids:
            continue
        seen_bids.add(bid)
        b = project.building(bid)
        if b is None or b.polygon is None or b.polygon.is_empty:
            continue
        coords = list(b.polygon.exterior.coords)
        if len(coords) < 2:
            continue
        z_base = float(b.base_z)
        z_top = float(b.base_z + b.height)
        has_top = abs(z_top - z_base) > 1e-9
        for i in range(len(coords) - 1):
            x0, y0 = float(coords[i][0]), float(coords[i][1])
            x1, y1 = float(coords[i + 1][0]), float(coords[i + 1][1])
            if math.hypot(x1 - x0, y1 - y0) < 1e-9:
                continue
            for k in range(1, segs):
                t = k / float(segs)
                px = x0 + (x1 - x0) * t
                py = y0 + (y1 - y0) * t
                new_points.append(np.array([px, py, z_base], dtype=np.float64))
                if has_top:
                    new_points.append(np.array([px, py, z_top], dtype=np.float64))

    if not new_points:
        return 0
    project.checkpoint()
    project.guide_points.extend(new_points)
    return len(new_points)


def build_wall_louvres_mesh(
    building,
    wall_index: int = 0,
    count: int = 10,
    depth: float = 0.25,
    thickness: float = 0.04,
    orientation: str = "vertical",
) -> list[MeshPart]:
    """Build 3D architectural shading louvre fins along ``wall_index`` of *building*.

    Uses ``building.polygon.exterior.coords``, outward wall normal, and elevation range
    ``[base_z, base_z + height]``. Returns a ``list[MeshPart]`` ready to add as a model.
    """
    if building is None or building.polygon is None or building.polygon.is_empty:
        raise ValueError("Building has no valid footprint polygon.")
    coords = list(building.polygon.exterior.coords)
    n_edges = len(coords) - 1
    if n_edges < 1:
        raise ValueError("Building footprint has no wall edges.")
    idx = int(wall_index)
    if not (0 <= idx < n_edges):
        raise ValueError(f"wall_index {idx} is out of range (0..{n_edges - 1}).")

    n_fins = int(count)
    if n_fins < 1:
        raise ValueError("Louvre count must be at least 1.")
    d = float(depth)
    t = float(thickness)
    if not (math.isfinite(d) and d > 0.0):
        raise ValueError("Louvre depth must be a positive number.")
    if not (math.isfinite(t) and t > 0.0):
        raise ValueError("Louvre thickness must be a positive number.")

    mode = str(orientation or "vertical").strip().lower()
    if mode not in ("vertical", "horizontal"):
        raise ValueError("Orientation must be 'vertical' or 'horizontal'.")

    p0 = np.array([float(coords[idx][0]), float(coords[idx][1])], dtype=np.float64)
    p1 = np.array([float(coords[idx + 1][0]), float(coords[idx + 1][1])], dtype=np.float64)
    edge = p1 - p0
    wall_len = float(np.linalg.norm(edge))
    if wall_len < 1e-6:
        raise ValueError("Selected wall edge has zero length.")

    z0 = float(building.base_z)
    wall_h = float(building.height)
    if not (math.isfinite(wall_h) and wall_h > 1e-6):
        raise ValueError("Building height must be positive.")

    u2 = edge / wall_len
    if building.polygon.exterior.is_ccw:
        n2 = np.array([u2[1], -u2[0]], dtype=np.float64)
    else:
        n2 = np.array([-u2[1], u2[0]], dtype=np.float64)

    u3 = np.array([u2[0], u2[1], 0.0], dtype=np.float64)
    n3 = np.array([n2[0], n2[1], 0.0], dtype=np.float64)
    v3 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    base_origin = np.array([p0[0], p0[1], z0], dtype=np.float64)
    gap = 0.01  # slight offset off wall to avoid coplanar z-fighting

    all_v: list[np.ndarray] = []
    all_f: list[np.ndarray] = []
    v_offset = 0

    if mode == "vertical":
        half_t = min(0.5 * t, wall_len / (2.2 * n_fins))
        for i in range(n_fins):
            center_s = wall_len * (i + 0.5) / n_fins
            s0 = max(0.0, center_s - half_t)
            s1 = min(wall_len, center_s + half_t)
            width_s = s1 - s0
            if width_s <= 1e-9:
                continue
            box_o = base_origin + s0 * u3 + gap * n3
            bv, bf = _make_box_mesh(box_o, width_s * u3, d * n3, wall_h * v3)
            all_v.append(bv)
            all_f.append(bf + v_offset)
            v_offset += len(bv)
    else:
        half_t = min(0.5 * t, wall_h / (2.2 * n_fins))
        for i in range(n_fins):
            center_z = wall_h * (i + 0.5) / n_fins
            za = max(0.0, center_z - half_t)
            zb = min(wall_h, center_z + half_t)
            thick_z = zb - za
            if thick_z <= 1e-9:
                continue
            box_o = base_origin + gap * n3 + za * v3
            bv, bf = _make_box_mesh(box_o, wall_len * u3, d * n3, thick_z * v3)
            all_v.append(bv)
            all_f.append(bf + v_offset)
            v_offset += len(bv)

    if not all_v:
        raise ValueError("Unable to construct louvre geometry on the selected wall.")

    part = MeshPart(
        vertices=np.vstack(all_v),
        faces=np.vstack(all_f).astype(np.int64),
        color=LOUVRE_COLOUR,
        name=f"Louvres ({mode})",
    )
    return [part]


def _append_box(
    vs: list[np.ndarray],
    fs: list[np.ndarray],
    offset: int,
    origin,
    ax,
    ay,
    az,
) -> int:
    bv, bf = _make_box_mesh(
        np.asarray(origin, dtype=np.float64),
        np.asarray(ax, dtype=np.float64),
        np.asarray(ay, dtype=np.float64),
        np.asarray(az, dtype=np.float64),
    )
    vs.append(bv)
    fs.append(bf + offset)
    return offset + len(bv)


def build_sunshade_mesh(
    width: float = 1.8,
    depth: float = 0.65,
    thickness: float = 0.10,
    side_fins: bool = True,
    fin_drop: float = 0.4,
) -> list[MeshPart]:
    """Build a residential Window/Door Sunshade (Chajja) canopy with optional vertical side fins.

    Centered along X (``[-width/2, +width/2]``), projecting outward along ``+Y`` (``[0, depth]``),
    with lowest point at ``z = 0``. Returns closed :class:`MeshPart` objects.
    """
    w = float(width)
    d = float(depth)
    t = float(thickness)
    drop = float(fin_drop)
    if not (math.isfinite(w) and w > 0.0):
        raise ValueError("Sunshade width must be a positive number.")
    if not (math.isfinite(d) and d > 0.0):
        raise ValueError("Sunshade depth must be a positive number.")
    if not (math.isfinite(t) and t > 0.0):
        raise ValueError("Sunshade thickness must be a positive number.")
    if side_fins and not (math.isfinite(drop) and drop > 0.0):
        raise ValueError("Sunshade fin_drop must be a positive number when side_fins is True.")

    hx = 0.5 * w
    slab_z0 = drop if side_fins else 0.0

    slab_v, slab_f = _make_box_mesh(
        np.array([-hx, 0.0, slab_z0], dtype=np.float64),
        np.array([w, 0.0, 0.0], dtype=np.float64),
        np.array([0.0, d, 0.0], dtype=np.float64),
        np.array([0.0, 0.0, t], dtype=np.float64),
    )
    parts = [
        MeshPart(
            vertices=slab_v,
            faces=slab_f,
            color=SUNSHADE_COLOUR,
            name="Sunshade Canopy",
        )
    ]

    if side_fins:
        fin_t = min(t, w * 0.25)
        fv: list[np.ndarray] = []
        ff: list[np.ndarray] = []
        off = 0
        # Left vertical side fin
        off = _append_box(fv, ff, off, (-hx, 0.0, 0.0), (fin_t, 0.0, 0.0), (0.0, d, 0.0), (0.0, 0.0, drop))
        # Right vertical side fin
        off = _append_box(fv, ff, off, (hx - fin_t, 0.0, 0.0), (fin_t, 0.0, 0.0), (0.0, d, 0.0), (0.0, 0.0, drop))
        parts.append(
            MeshPart(
                vertices=np.vstack(fv),
                faces=np.vstack(ff).astype(np.int64),
                color=(198, 192, 182),
                name="Sunshade Side Fins",
            )
        )
    return parts


def _clip_line_to_rect(
    p0: tuple[float, float],
    p1: tuple[float, float],
    x_min: float,
    x_max: float,
    z_min: float,
    z_max: float,
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Liang-Barsky clip of 2D segment *p0-p1* to ``[x_min, x_max] × [z_min, z_max]``."""
    x0, z0 = p0
    dx = p1[0] - x0
    dz = p1[1] - z0
    t0, t1 = 0.0, 1.0
    for p, q in (
        (-dx, x0 - x_min),
        (dx, x_max - x0),
        (-dz, z0 - z_min),
        (dz, z_max - z0),
    ):
        if abs(p) < 1e-12:
            if q < 0.0:
                return None
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return None
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return None
                if r < t1:
                    t1 = r
    if t1 <= t0 + 1e-9:
        return None
    return (x0 + t0 * dx, z0 + t0 * dz), (x0 + t1 * dx, z0 + t1 * dz)


def build_jali_screen_mesh(
    width: float = 2.0,
    height: float = 2.4,
    thickness: float = 0.05,
    pattern: str = "grid",
    cell_size: float = 0.25,
) -> list[MeshPart]:
    """Build a perforated architectural facade Jali / decorative screen panel.

    Supports ``'grid'`` (orthogonal lattice), ``'diamond'`` (±45° diagonal criss-cross lattice),
    and ``'slats'`` (horizontal architectural breeze screen). Centered in X (``[-width/2, +width/2]``),
    thickness along ``+Y`` (``[0, thickness]``), vertical height along ``+Z`` (``[0, height]``).
    """
    w = float(width)
    h = float(height)
    t = float(thickness)
    cs = float(cell_size)
    pat = str(pattern or "grid").strip().lower()
    if not (math.isfinite(w) and w > 0.0):
        raise ValueError("Jali screen width must be a positive number.")
    if not (math.isfinite(h) and h > 0.0):
        raise ValueError("Jali screen height must be a positive number.")
    if not (math.isfinite(t) and t > 0.0):
        raise ValueError("Jali screen thickness must be a positive number.")
    if not (math.isfinite(cs) and cs > 0.0):
        raise ValueError("Jali cell_size must be a positive number.")
    if pat not in ("grid", "diamond", "slats"):
        raise ValueError("Jali pattern must be 'grid', 'diamond', or 'slats'.")

    hx = 0.5 * w
    frame = max(0.015, min(0.045, cs * 0.22, w * 0.12, h * 0.12))
    bar = max(0.012, min(0.032, cs * 0.16, frame * 0.85))
    inner_t = max(0.008, t * 0.85)
    y_in = 0.5 * (t - inner_t)

    # Outer perimeter frame
    fv: list[np.ndarray] = []
    ff: list[np.ndarray] = []
    foff = 0
    foff = _append_box(fv, ff, foff, (-hx, 0.0, 0.0), (w, 0.0, 0.0), (0.0, t, 0.0), (0.0, 0.0, frame))
    foff = _append_box(fv, ff, foff, (-hx, 0.0, h - frame), (w, 0.0, 0.0), (0.0, t, 0.0), (0.0, 0.0, frame))
    foff = _append_box(fv, ff, foff, (-hx, 0.0, frame), (frame, 0.0, 0.0), (0.0, t, 0.0), (0.0, 0.0, h - 2.0 * frame))
    foff = _append_box(fv, ff, foff, (hx - frame, 0.0, frame), (frame, 0.0, 0.0), (0.0, t, 0.0), (0.0, 0.0, h - 2.0 * frame))

    ix0, ix1 = -hx + frame, hx - frame
    iz0, iz1 = frame, h - frame
    iw, ih = ix1 - ix0, iz1 - iz0

    iv: list[np.ndarray] = []
    ifaces: list[np.ndarray] = []
    ioff = 0

    if iw > 1e-4 and ih > 1e-4:
        if pat == "grid":
            n_cols = max(2, int(round(iw / cs)))
            n_rows = max(2, int(round(ih / cs)))
            for i in range(1, n_cols):
                cx = ix0 + iw * (i / float(n_cols))
                ioff = _append_box(
                    iv, ifaces, ioff,
                    (cx - 0.5 * bar, y_in, iz0),
                    (bar, 0.0, 0.0),
                    (0.0, inner_t, 0.0),
                    (0.0, 0.0, ih),
                )
            for j in range(1, n_rows):
                cz = iz0 + ih * (j / float(n_rows))
                ioff = _append_box(
                    iv, ifaces, ioff,
                    (ix0, y_in, cz - 0.5 * bar),
                    (iw, 0.0, 0.0),
                    (0.0, inner_t, 0.0),
                    (0.0, 0.0, bar),
                )
        elif pat == "slats":
            n_rows = max(2, int(round(ih / cs)))
            slat_h = max(bar, min(cs * 0.42, ih / (n_rows * 1.6)))
            for j in range(1, n_rows):
                cz = iz0 + ih * (j / float(n_rows))
                ioff = _append_box(
                    iv, ifaces, ioff,
                    (ix0, y_in, cz - 0.5 * slat_h),
                    (iw, 0.0, 0.0),
                    (0.0, inner_t, 0.0),
                    (0.0, 0.0, slat_h),
                )
            # Central vertical stiffener on wide slat panels
            if iw > 1.2:
                ioff = _append_box(
                    iv, ifaces, ioff,
                    (-0.5 * bar, y_in, iz0),
                    (bar, 0.0, 0.0),
                    (0.0, inner_t, 0.0),
                    (0.0, 0.0, ih),
                )
        else:  # diamond (+45° and -45° criss-cross lattice)
            step = max(bar * 2.2, cs * math.sqrt(2.0))
            span_diag = iw + ih
            # +45° lines: z - x = c
            c_min = iz0 - ix1
            c_max = iz1 - ix0
            c_val = c_min + 0.5 * step
            while c_val < c_max - 1e-6:
                clipped = _clip_line_to_rect(
                    (ix0 - span_diag, ix0 - span_diag + c_val),
                    (ix1 + span_diag, ix1 + span_diag + c_val),
                    ix0, ix1, iz0, iz1,
                )
                if clipped is not None:
                    (xa, za), (xb, zb) = clipped
                    seg_len = math.hypot(xb - xa, zb - za)
                    if seg_len > bar:
                        ux, uz = (xb - xa) / seg_len, (zb - za) / seg_len
                        vx, vz = -uz, ux
                        ioff = _append_box(
                            iv, ifaces, ioff,
                            (xa - 0.5 * bar * vx, y_in, za - 0.5 * bar * vz),
                            (seg_len * ux, 0.0, seg_len * uz),
                            (0.0, inner_t, 0.0),
                            (bar * vx, 0.0, bar * vz),
                        )
                c_val += step

            # -45° lines: z + x = c
            c_min2 = iz0 + ix0
            c_max2 = iz1 + ix1
            c_val = c_min2 + 0.5 * step
            while c_val < c_max2 - 1e-6:
                clipped = _clip_line_to_rect(
                    (ix0 - span_diag, c_val - (ix0 - span_diag)),
                    (ix1 + span_diag, c_val - (ix1 + span_diag)),
                    ix0, ix1, iz0, iz1,
                )
                if clipped is not None:
                    (xa, za), (xb, zb) = clipped
                    seg_len = math.hypot(xb - xa, zb - za)
                    if seg_len > bar:
                        ux, uz = (xb - xa) / seg_len, (zb - za) / seg_len
                        vx, vz = -uz, ux
                        ioff = _append_box(
                            iv, ifaces, ioff,
                            (xa - 0.5 * bar * vx, y_in, za - 0.5 * bar * vz),
                            (seg_len * ux, 0.0, seg_len * uz),
                            (0.0, inner_t, 0.0),
                            (bar * vx, 0.0, bar * vz),
                        )
                c_val += step

    parts = [
        MeshPart(
            vertices=np.vstack(fv),
            faces=np.vstack(ff).astype(np.int64),
            color=(176, 164, 148),
            name=f"Jali Frame ({pat})",
        )
    ]
    if iv:
        parts.append(
            MeshPart(
                vertices=np.vstack(iv),
                faces=np.vstack(ifaces).astype(np.int64),
                color=JALI_COLOUR,
                name=f"Jali Screen ({pat})",
            )
        )
    return parts


def build_roof_rafters_mesh(
    span: float = 6.0,
    length: float = 8.0,
    pitch_deg: float = 25.0,
    spacing: float = 0.6,
    rafter_w: float = 0.06,
    rafter_h: float = 0.15,
    purlins: bool = True,
) -> list[MeshPart]:
    """Build parametric exposed timber/steel gable roof rafters, ridge beam, and optional purlins.

    Spans ``[-span/2, +span/2]`` along X and ``[0, length]`` along Y, rising to the ridge
    at ``x = 0`` with slope angle ``pitch_deg``. Returns closed :class:`MeshPart` objects.
    """
    sp = float(span)
    ln = float(length)
    pitch = float(pitch_deg)
    spc = float(spacing)
    rw = float(rafter_w)
    rh = float(rafter_h)
    if not (math.isfinite(sp) and sp > 0.2):
        raise ValueError("Roof span must be greater than 0.2 m.")
    if not (math.isfinite(ln) and ln > 0.2):
        raise ValueError("Roof length must be greater than 0.2 m.")
    if not (math.isfinite(pitch) and 0.0 <= pitch < 75.0):
        raise ValueError("Roof pitch_deg must be in [0, 75) degrees.")
    if not (math.isfinite(spc) and spc > 0.05):
        raise ValueError("Rafter spacing must be greater than 0.05 m.")
    if not (math.isfinite(rw) and rw > 0.005):
        raise ValueError("Rafter width must be positive.")
    if not (math.isfinite(rh) and rh > 0.01):
        raise ValueError("Rafter depth must be positive.")

    hs = 0.5 * sp
    theta = math.radians(pitch)
    rise = hs * math.tan(theta)
    slope_len = math.hypot(hs, rise)
    cos_t, sin_t = math.cos(theta), math.sin(theta)

    u_left = np.array([cos_t, 0.0, sin_t], dtype=np.float64)
    n_left = np.array([-sin_t, 0.0, cos_t], dtype=np.float64)
    u_right = np.array([-cos_t, 0.0, sin_t], dtype=np.float64)
    n_right = np.array([sin_t, 0.0, cos_t], dtype=np.float64)
    y_axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    n_bays = max(1, int(math.ceil(ln / spc)))
    y_positions = np.linspace(0.0, max(0.0, ln - rw), n_bays + 1)

    rv: list[np.ndarray] = []
    rf: list[np.ndarray] = []
    roff = 0
    for y in y_positions:
        y_f = float(y)
        # Left rafter
        roff = _append_box(
            rv, rf, roff,
            np.array([-hs, y_f, 0.0], dtype=np.float64),
            slope_len * u_left,
            rw * y_axis,
            rh * n_left,
        )
        # Right rafter
        roff = _append_box(
            rv, rf, roff,
            np.array([hs, y_f, 0.0], dtype=np.float64),
            slope_len * u_right,
            rw * y_axis,
            rh * n_right,
        )

    parts = [
        MeshPart(
            vertices=np.vstack(rv),
            faces=np.vstack(rf).astype(np.int64),
            color=RAFTER_COLOUR,
            name="Roof Rafters",
        )
    ]

    # Ridge beam running the full roof length at the apex
    ridge_h = rh * 1.25
    ridge_v, ridge_f = _make_box_mesh(
        np.array([-0.5 * rw, 0.0, rise - 0.25 * rh], dtype=np.float64),
        np.array([rw, 0.0, 0.0], dtype=np.float64),
        np.array([0.0, ln, 0.0], dtype=np.float64),
        np.array([0.0, 0.0, ridge_h], dtype=np.float64),
    )
    parts.append(
        MeshPart(
            vertices=ridge_v,
            faces=ridge_f,
            color=RIDGE_COLOUR,
            name="Ridge Beam",
        )
    )

    if purlins:
        pw = max(0.04, rw * 0.9)
        ph = max(0.05, rh * 0.45)
        n_purlins = max(2, int(round(slope_len / max(spc * 1.5, 0.75))) + 1)
        stations = np.linspace(0.08, 0.92, n_purlins)
        pv: list[np.ndarray] = []
        pf: list[np.ndarray] = []
        poff = 0
        for s_frac in stations:
            dist = float(s_frac) * slope_len
            p_left = np.array([-hs, 0.0, 0.0], dtype=np.float64) + (dist - 0.5 * pw) * u_left + rh * n_left
            poff = _append_box(pv, pf, poff, p_left, pw * u_left, ln * y_axis, ph * n_left)
            p_right = np.array([hs, 0.0, 0.0], dtype=np.float64) + (dist - 0.5 * pw) * u_right + rh * n_right
            poff = _append_box(pv, pf, poff, p_right, pw * u_right, ln * y_axis, ph * n_right)
        parts.append(
            MeshPart(
                vertices=np.vstack(pv),
                faces=np.vstack(pf).astype(np.int64),
                color=PURLIN_COLOUR,
                name="Roof Purlins",
            )
        )

    return parts


def randomize_selection_transform(
    project,
    bids: Iterable[int],
    mids: Iterable[int],
    scale_min: float = 0.85,
    scale_max: float = 1.15,
    yaw_min: float = 0.0,
    yaw_max: float = 360.0,
    seed: int | None = None,
) -> dict:
    """Randomize uniform scale and Z-rotation independently for each selected item in one undo step.

    Ideal for natural-looking trees, shrubs, rocks, and architectural entourage. Passing an integer
    *seed* makes the generated scale and yaw transforms 100% deterministic.

    Returns::

        {"count": int, "buildings": {bid: {"scale": float, "yaw_deg": float}},
         "models": {mid: {"scale": float, "yaw_deg": float}}}
    """
    s_lo, s_hi = float(scale_min), float(scale_max)
    y_lo, y_hi = float(yaw_min), float(yaw_max)
    if not (math.isfinite(s_lo) and math.isfinite(s_hi) and s_lo > 0.0 and s_hi >= s_lo):
        raise ValueError("Scale range must satisfy 0 < scale_min <= scale_max.")
    if not (math.isfinite(y_lo) and math.isfinite(y_hi) and y_hi >= y_lo):
        raise ValueError("Yaw range must satisfy yaw_min <= yaw_max.")

    locked_b, locked_m = project.locked_items()
    valid_b = {b.id for b in project.buildings}
    valid_m = {m.id for m in project.models}
    target_bids = sorted(({int(i) for i in (bids or ())} & valid_b) - locked_b)
    bid_set = set(target_bids)
    attached_map = getattr(project, "attached", {}) or {}
    target_mids = sorted(
        m_id
        for m_id in (({int(i) for i in (mids or ())} & valid_m) - locked_m)
        if attached_map.get(m_id) not in bid_set
    )

    if not target_bids and not target_mids:
        return {"count": 0, "buildings": {}, "models": {}}

    rng = random.Random(seed)
    b_res: dict[int, dict[str, float]] = {}
    m_res: dict[int, dict[str, float]] = {}

    project.checkpoint()
    for bid in target_bids:
        s = rng.uniform(s_lo, s_hi)
        yaw = rng.uniform(y_lo, y_hi)
        if abs(s - 1.0) > 1e-9:
            project.scale_items([bid], [], s, checkpoint=False)
        if abs(yaw) > 1e-9:
            project.rotate_items([bid], [], yaw, checkpoint=False)
        b_res[bid] = {"scale": s, "yaw_deg": yaw}

    for mid in target_mids:
        s = rng.uniform(s_lo, s_hi)
        yaw = rng.uniform(y_lo, y_hi)
        if abs(s - 1.0) > 1e-9:
            project.scale_items([], [mid], s, checkpoint=False)
        if abs(yaw) > 1e-9:
            project.rotate_items([], [mid], yaw, checkpoint=False)
        m_res[mid] = {"scale": s, "yaw_deg": yaw}

    return {"count": len(b_res) + len(m_res), "buildings": b_res, "models": m_res}


def mirror_selection(
    project,
    bids: Iterable[int],
    mids: Iterable[int],
    axis: str = "x",
    copy: bool = True,
    origin: float = 0.0,
) -> tuple[list[int], list[int]]:
    """Mirror selected buildings and/or models across the ``x``, ``y``, or ``z`` coordinate plane.

    - ``axis='x'`` reflects X across the plane ``x = origin`` (YZ plane).
    - ``axis='y'`` reflects Y across the plane ``y = origin`` (XZ plane).
    - ``axis='z'`` reflects Z across the plane ``z = origin`` (XY plane).

    With ``copy=True`` (default), keeps originals and returns ``(new_bids, new_mids)``.
    With ``copy=False``, mirrors in-place and returns the mirrored ``(bids, mids)``.
    All changes occur in a single undo checkpoint.
    """
    ax = str(axis or "x").strip().lower()
    if ax not in ("x", "y", "z"):
        raise ValueError("Mirror axis must be 'x', 'y', or 'z'.")
    coord = float(origin)
    if not math.isfinite(coord):
        raise ValueError("Mirror plane origin must be a finite number.")

    bid_list = [int(i) for i in (bids or ())]
    mid_list = [int(i) for i in (mids or ())]
    if not bid_list and not mid_list:
        raise ValueError("Select at least one building or model first.")

    if ax == "x":
        nb, nm = project.mirror_items(bid_list, mid_list, (coord, 0.0), (coord, 1.0), keep_original=bool(copy))
        return [int(i) for i in nb], [int(i) for i in nm]
    if ax == "y":
        nb, nm = project.mirror_items(bid_list, mid_list, (0.0, coord), (1.0, coord), keep_original=bool(copy))
        return [int(i) for i in nb], [int(i) for i in nm]

    # Z-plane mirror: (x, y, z) -> (x, y, 2 * coord - z)
    from .project import ModelObject, _solid_of, _with_solid

    locked_b, locked_m = project.locked_items()
    sel_b = {b.id for b in project.buildings if b.id in set(bid_list)}
    sel_m = {m.id for m in project.models if m.id in set(mid_list)}
    if not copy:
        sel_b -= locked_b
        sel_m -= locked_m
    if not sel_b and not sel_m:
        return [], []

    a = np.eye(4, dtype=np.float64)
    a[2, 2] = -1.0
    a[2, 3] = 2.0 * coord

    project.checkpoint()
    if copy:
        next_b = max((b.id for b in project.buildings), default=0) + 1
        next_m = project._next_model_id()
        out_b: list[int] = []
        out_m: list[int] = []
        for b in list(project.buildings):
            if b.id not in sel_b:
                continue
            mir_solid = _solid_of(b).transformed(a)
            nb = replace(_with_solid(b, mir_solid), id=next_b, roof=None)
            next_b += 1
            project.buildings.append(nb)
            out_b.append(nb.id)
        for m in list(project.models):
            if m.id not in sel_m:
                continue
            nm = ModelObject(
                id=next_m,
                name=project._unique_model_name(f"{m.name} copy"),
                parts=list(m.parts),
                matrix=a @ m.matrix,
                layer=m.layer,
                source=m.source,
                color=m.color,
            )
            next_m += 1
            project.models.append(nm)
            out_m.append(nm.id)
        if out_b:
            project._rebuild()
        return out_b, out_m

    # In-place Z-plane mirror
    updated_b: list[int] = []
    for i, b in enumerate(project.buildings):
        if b.id in sel_b:
            mir_solid = _solid_of(b).transformed(a)
            project.buildings[i] = replace(_with_solid(b, mir_solid), roof=None)
            updated_b.append(b.id)
    updated_m: list[int] = []
    for m in project.models:
        if m.id in sel_m:
            m.matrix = a @ m.matrix
            m._bounds_cache = None
            updated_m.append(m.id)
    if updated_b:
        project._rebuild()
    return updated_b, updated_m


def _sample_mesh_z(world_v: np.ndarray, faces: np.ndarray, x: float, y: float) -> float | None:
    """Return the highest interpolated Z on triangle mesh ``(world_v, faces)`` at ``(x, y)``."""
    if not len(faces):
        return None
    tris = world_v[faces]  # (M, 3, 3)
    x0, y0 = tris[:, 0, 0], tris[:, 0, 1]
    x1, y1 = tris[:, 1, 0], tris[:, 1, 1]
    x2, y2 = tris[:, 2, 0], tris[:, 2, 1]
    # Quick bounding-box prefilter
    in_box = (
        (np.minimum(np.minimum(x0, x1), x2) <= x + 1e-6)
        & (np.maximum(np.maximum(x0, x1), x2) >= x - 1e-6)
        & (np.minimum(np.minimum(y0, y1), y2) <= y + 1e-6)
        & (np.maximum(np.maximum(y0, y1), y2) >= y - 1e-6)
    )
    cand = np.flatnonzero(in_box)
    if not len(cand):
        return None
    best_z: float | None = None
    for idx in cand.tolist():
        ax, ay, az = tris[idx, 0]
        bx, by, bz = tris[idx, 1]
        cx, cy, cz = tris[idx, 2]
        denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(denom) < 1e-12:
            continue
        w0 = ((by - cy) * (x - cx) + (cx - bx) * (y - cy)) / denom
        w1 = ((cy - ay) * (x - cx) + (ax - cx) * (y - cy)) / denom
        w2 = 1.0 - w0 - w1
        if w0 >= -1e-6 and w1 >= -1e-6 and w2 >= -1e-6:
            z_val = float(w0 * az + w1 * bz + w2 * cz)
            if best_z is None or z_val > best_z:
                best_z = z_val
    return best_z


def _terrain_surface_z(project, x: float, y: float, excluded_mids: set[int]) -> float:
    """Sample DEM terrain surface elevation at ``(x, y)`` if present, else ground ``0.0``."""
    if getattr(project, "is_point_cloud", False) or getattr(project, "_ground", None) is not None:
        return float(project.ground_z((x, y)))

    # Check if an unselected DEM / terrain mesh model is present in the project.
    for m in getattr(project, "models", ()) or ():
        if m.id in excluded_mids:
            continue
        src = str(getattr(m, "source", "") or "").lower()
        name = str(getattr(m, "name", "") or "").strip().lower()
        if src.startswith("auto:terrain") or src.startswith("terrain:") or name == "terrain":
            wv, wf = m.world_mesh()
            hit = _sample_mesh_z(wv, wf, x, y)
            if hit is not None:
                return hit
    return 0.0


def drop_to_surface(project, bids: Iterable[int], mids: Iterable[int]) -> int:
    """Drop selected buildings and models onto the DEM terrain surface (if present) or ground ``Z = 0``.

    Skips locked items, records a single ``project.checkpoint()``, and returns the count of items moved.
    """
    locked_b, locked_m = project.locked_items()
    bid_set = {int(i) for i in (bids or ())} - locked_b
    mid_set = {int(i) for i in (mids or ())} - locked_m

    b_moves: list[tuple[int, float]] = []
    for b in project.buildings:
        if b.id not in bid_set:
            continue
        c = b.polygon.centroid
        gz = _terrain_surface_z(project, float(c.x), float(c.y), mid_set)
        dz = gz - float(b.base_z)
        if abs(dz) > 1e-9:
            b_moves.append((b.id, dz))

    moved_bid_set = {bid for bid, _ in b_moves}
    attached_map = getattr(project, "attached", {}) or {}

    m_moves: list[tuple[int, float]] = []
    for m in project.models:
        if m.id not in mid_set:
            continue
        if attached_map.get(m.id) in moved_bid_set:
            continue
        lo, hi = m.bounds()
        cx = 0.5 * float(lo[0] + hi[0])
        cy = 0.5 * float(lo[1] + hi[1])
        gz = _terrain_surface_z(project, cx, cy, mid_set)
        dz = gz - float(lo[2])
        if abs(dz) > 1e-9:
            m_moves.append((m.id, dz))

    if not b_moves and not m_moves:
        return 0

    project.checkpoint()
    for bid, dz in b_moves:
        project.move_items([bid], [], 0.0, 0.0, dz, checkpoint=False)
    for mid, dz in m_moves:
        project.move_items([], [mid], 0.0, 0.0, dz, checkpoint=False)
    return len(b_moves) + len(m_moves)


def extrude_along_vector(
    footprint,
    vector: Iterable[float],
    base_z: float = 0.0,
) -> Solid:
    """Extrude a 2D footprint polygon (or building footprint) along a 3D vector ``(vx, vy, vz)``.

    Creates a skewed/angled closed :class:`Solid` (e.g., leaning columns, tilted canopies, or
    angled cantilevers) with exact planar parallelogram sides and outward-facing normals.
    """
    if hasattr(footprint, "polygon") and hasattr(footprint, "base_z"):
        poly = footprint.polygon
        z0 = float(footprint.base_z)
    elif isinstance(footprint, Polygon):
        poly = footprint
        z0 = float(base_z)
    else:
        poly = Polygon([(float(p[0]), float(p[1])) for p in footprint])
        z0 = float(base_z)

    if poly is None or poly.is_empty or float(poly.area) <= 1e-9:
        raise FaceError("Footprint polygon must have positive area.")
    vec = np.asarray(list(vector), dtype=np.float64).reshape(-1)
    if vec.size != 3 or not np.all(np.isfinite(vec)):
        raise FaceError("Extrusion vector must be a finite 3D tuple (vx, vy, vz).")
    vx, vy, vz = float(vec[0]), float(vec[1]), float(vec[2])
    if abs(vz) < 1e-6:
        raise FaceError("Extrusion vector must have a non-zero Z component.")

    poly = orient(poly, 1.0)
    V: list[tuple[float, float, float]] = []
    floor_loops: list[list[int]] = []
    roof_loops: list[list[int]] = []
    walls: list[list[list[int]]] = []
    flip = vz < 0.0

    for ring in [poly.exterior, *poly.interiors]:
        xy = np.asarray(ring.coords, dtype=np.float64)[:-1, :2]
        n = len(xy)
        base = len(V)
        V.extend((float(x), float(y), z0) for x, y in xy)
        V.extend((float(x) + vx, float(y) + vy, z0 + vz) for x, y in xy)
        bottom = list(range(base, base + n))
        top = list(range(base + n, base + 2 * n))
        if not flip:
            floor_loops.append(bottom[::-1])
            roof_loops.append(top)
            for k in range(n):
                nk = (k + 1) % n
                walls.append([[bottom[k], bottom[nk], top[nk], top[k]]])
        else:
            floor_loops.append(bottom)
            roof_loops.append(top[::-1])
            for k in range(n):
                nk = (k + 1) % n
                walls.append([[bottom[nk], bottom[k], top[k], top[nk]]])

    out = Solid._cleaned(V, [floor_loops, roof_loops, *walls], drop_degenerate=True)
    if not out.is_closed() or out.volume() <= 1e-9:
        raise FaceError("Extrusion along vector did not produce a valid closed solid.")
    return out


def drop_selection_to_ground(project, bids: Iterable[int], mids: Iterable[int]) -> int:
    """Drop selected buildings (``base_z = ground_z``) and models (``min_z = ground_z``) onto terrain/ground.

    Uses ``project.ground_z((cx, cy))`` for each item's XY center, skips locked items, records a
    single ``project.checkpoint()``, and returns the count of items moved.
    """
    locked_b, locked_m = project.locked_items()
    bid_set = {int(i) for i in (bids or ())} - locked_b
    mid_set = {int(i) for i in (mids or ())} - locked_m

    # Compute all target Z shifts BEFORE mutating any building so ground_z stays consistent.
    b_moves: list[tuple[int, float]] = []
    for b in project.buildings:
        if b.id not in bid_set:
            continue
        c = b.polygon.centroid
        gz = float(project.ground_z((float(c.x), float(c.y))))
        dz = gz - float(b.base_z)
        if abs(dz) > 1e-9:
            b_moves.append((b.id, dz))

    moved_bid_set = {bid for bid, _ in b_moves}
    attached_map = getattr(project, "attached", {}) or {}

    m_moves: list[tuple[int, float]] = []
    for m in project.models:
        if m.id not in mid_set:
            continue
        # Models attached to a moved building travel automatically with that building.
        if attached_map.get(m.id) in moved_bid_set:
            continue
        lo, hi = m.bounds()
        cx = 0.5 * float(lo[0] + hi[0])
        cy = 0.5 * float(lo[1] + hi[1])
        gz = float(project.ground_z((cx, cy)))
        dz = gz - float(lo[2])
        if abs(dz) > 1e-9:
            m_moves.append((m.id, dz))

    if not b_moves and not m_moves:
        return 0

    project.checkpoint()
    for bid, dz in b_moves:
        project.move_items([bid], [], 0.0, 0.0, dz, checkpoint=False)
    for mid, dz in m_moves:
        project.move_items([], [mid], 0.0, 0.0, dz, checkpoint=False)
    return len(b_moves) + len(m_moves)


def run_cleanup3(
    project,
    *,
    purge_unused: bool = True,
    simplify_tol: float = 0.01,
    remove_tiny_area: float = 0.05,
) -> dict:
    """CleanUp³: purge unused tags/components, simplify collinear vertices, remove tiny degenerate buildings.

    All changes are collapsed into at most one undo checkpoint. Returns::

        {
            "purged_components": int,
            "purged_tags": int,
            "simplified_buildings": int,
            "removed_tiny": int,
        }
    """
    tol = float(simplify_tol)
    min_area = float(remove_tiny_area)
    if not math.isfinite(tol) or tol < 0.0:
        raise ValueError("simplify_tol must be a non-negative finite number.")
    if not math.isfinite(min_area) or min_area < 0.0:
        raise ValueError("remove_tiny_area must be a non-negative finite number.")

    undo_before = len(project._undo)
    locked_b, _ = project.locked_items()

    tiny_ids: list[int] = []
    simplified_polys: dict[int, Polygon] = {}

    for b in project.buildings:
        if b.id in locked_b:
            continue
        poly = b.polygon
        if min_area > 0.0 and (poly is None or poly.is_empty or float(poly.area) < min_area):
            tiny_ids.append(b.id)
            continue
        if tol > 0.0 and b.solid is None and poly is not None and not poly.is_empty:
            old_verts = _ring_vertex_count(poly)
            old_area = float(poly.area)
            cand = poly.simplify(tol, preserve_topology=True)
            if (
                isinstance(cand, Polygon)
                and not cand.is_empty
                and cand.is_valid
                and _ring_vertex_count(cand) < old_verts
                and old_area > 0.0
                and abs(float(cand.area) - old_area) <= max(1e-4, 0.02 * old_area)
            ):
                simplified_polys[b.id] = orient(cand, 1.0)

    if tiny_ids or simplified_polys:
        project.checkpoint()
        if tiny_ids:
            project.remove_buildings(tiny_ids)
        if simplified_polys:
            for i, b in enumerate(project.buildings):
                new_poly = simplified_polys.get(b.id)
                if new_poly is not None:
                    project.buildings[i] = replace(b, polygon=new_poly)
            project._rebuild()

    purged_components = 0
    purged_tags = 0
    if purge_unused:
        purged = quick_ops.purge_unused(project)
        purged_components = len(purged.get("components", ()))
        purged_tags = len(purged.get("tags", ()))

    # Collapse multiple sub-checkpoints into a single atomic undo step for CleanUp³.
    if len(project._undo) > undo_before + 1:
        del project._undo[undo_before + 1 :]

    return {
        "purged_components": purged_components,
        "purged_tags": purged_tags,
        "simplified_buildings": len(simplified_polys),
        "removed_tiny": len(tiny_ids),
    }


def invert_selection(project, cur_bids: Iterable[int], cur_mids: Iterable[int]) -> tuple[set[int], set[int]]:
    """Return ``(inverted_bids, inverted_mids)`` across all visible buildings and models in *project*."""
    hidden_b, hidden_m = project.hidden_items()
    all_b = {b.id for b in project.buildings} - hidden_b
    all_m = {m.id for m in project.models} - hidden_m
    sel_b = {int(i) for i in (cur_bids or ())}
    sel_m = {int(i) for i in (cur_mids or ())}
    return all_b - sel_b, all_m - sel_m


def _rgb_label(rgb) -> str | None:
    if rgb is None:
        return None
    try:
        r, g, b = int(rgb[0]), int(rgb[1]), int(rgb[2])
        return f"#{r:02x}{g:02x}{b:02x}"
    except Exception:
        return None


def _surface_material_label(project, building, surface_key: str, kind_const: int) -> str:
    """Resolve human-readable material label for a building surface (walls or roof)."""
    btex = getattr(project, "building_textures", {}).get(building.id, {}).get(surface_key)
    if btex is not None:
        name = getattr(btex, "name", "")
        if isinstance(name, str) and name.strip():
            return name.strip()
        return f"Custom {surface_key}"

    # Optional direct attributes (if populated on a custom/mock building)
    singular = "wall" if surface_key == "walls" else surface_key
    attr_tex = getattr(building, f"{singular}_texture", None)
    if attr_tex is not None:
        name = getattr(attr_tex, "name", attr_tex)
        if str(name).strip():
            return str(name).strip()

    ptex = getattr(project, "textures", {}).get(surface_key)
    if ptex is not None:
        name = getattr(ptex, "name", "")
        if isinstance(name, str) and name.strip():
            return name.strip()
        return f"Texture ({surface_key})"

    attr_col = getattr(building, f"{singular}_color", None)
    lbl = _rgb_label(attr_col)
    if lbl is not None:
        return lbl

    proj_col = getattr(project, "colors", {}).get(kind_const)
    lbl = _rgb_label(proj_col)
    if lbl is not None:
        return lbl

    return f"Default {surface_key}"


def _building_quantities(building) -> tuple[float, float, float, float]:
    """Return ``(wall_area_m2, roof_area_m2, floor_area_m2, volume_m3)`` for *building*."""
    solid = getattr(building, "solid", None)
    if solid is not None and getattr(solid, "faces", None):
        wall_a = roof_a = floor_a = 0.0
        for f_idx in range(len(solid.faces)):
            area = float(solid.area(f_idx))
            nz = float(solid.normal(f_idx)[2])
            if nz < -0.5:
                floor_a += area
            elif nz > 0.3:
                roof_a += area
            else:
                wall_a += area
        vol_attr = getattr(solid, "volume", None)
        if callable(vol_attr):
            vol = abs(float(vol_attr()))
        elif vol_attr is not None:
            vol = abs(float(vol_attr))
        else:
            vol = float(building.polygon.area) * max(0.0, float(building.height))
    else:
        poly = building.polygon
        if poly is None or poly.is_empty:
            return 0.0, 0.0, 0.0, 0.0
        floor_a = float(poly.area)
        roof_a = floor_a
        perim = float(poly.exterior.length) + sum(float(r.length) for r in poly.interiors)
        h = max(0.0, float(building.height))
        wall_a = perim * h
        vol = floor_a * h

    roof_piece = getattr(building, "roof", None)
    roof_solid = getattr(roof_piece, "solid", None) if roof_piece is not None else None
    if roof_solid is not None and getattr(roof_solid, "faces", None):
        sloped_roof_a = 0.0
        for f_idx in range(len(roof_solid.faces)):
            if float(roof_solid.normal(f_idx)[2]) > 0.3:
                sloped_roof_a += float(roof_solid.area(f_idx))
        if sloped_roof_a > 0.0:
            roof_a = sloped_roof_a
        rvol_attr = getattr(roof_solid, "volume", None)
        if callable(rvol_attr):
            vol += abs(float(rvol_attr()))

    return wall_a, roof_a, floor_a, vol


def compute_material_takeoff(project, bids: Iterable[int] | None = None) -> list[dict]:
    """Compute wall/roof/floor area (m²) and volume (m³) aggregated by building material label.

    If *bids* is given, computes only for those building IDs; otherwise uses all visible buildings.
    Each returned dict has keys: ``material``, ``count``, ``wall_area``, ``roof_area``,
    ``floor_area``, ``volume``.
    """
    if bids is not None:
        wanted = {int(i) for i in bids}
        buildings = [b for b in project.buildings if b.id in wanted]
    else:
        hidden_b, _ = project.hidden_items()
        buildings = [b for b in project.buildings if b.id not in hidden_b]

    buckets: dict[str, dict] = {}
    for b in buildings:
        wall_lbl = _surface_material_label(project, b, "walls", WALL)
        roof_lbl = _surface_material_label(project, b, "roof", ROOF)
        mat_label = wall_lbl if wall_lbl == roof_lbl else f"Walls: {wall_lbl} / Roof: {roof_lbl}"
        wall_a, roof_a, floor_a, vol = _building_quantities(b)
        entry = buckets.get(mat_label)
        if entry is None:
            buckets[mat_label] = {
                "material": mat_label,
                "count": 1,
                "wall_area": wall_a,
                "roof_area": roof_a,
                "floor_area": floor_a,
                "volume": vol,
            }
        else:
            entry["count"] += 1
            entry["wall_area"] += wall_a
            entry["roof_area"] += roof_a
            entry["floor_area"] += floor_a
            entry["volume"] += vol

    return sorted(buckets.values(), key=lambda r: (-r["volume"], r["material"]))


def format_takeoff_csv(rows: list[dict]) -> str:
    """Format *rows* from :func:`compute_material_takeoff` as RFC-4180 CSV text."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["Material", "Buildings", "Wall Area (m2)", "Roof Area (m2)", "Floor Area (m2)", "Volume (m3)"])
    for r in rows:
        writer.writerow([
            r.get("material", ""),
            int(r.get("count", 0)),
            f"{float(r.get('wall_area', 0.0)):.2f}",
            f"{float(r.get('roof_area', 0.0)):.2f}",
            f"{float(r.get('floor_area', 0.0)):.2f}",
            f"{float(r.get('volume', 0.0)):.2f}",
        ])
    if len(rows) > 1:
        writer.writerow([
            "TOTAL",
            sum(int(r.get("count", 0)) for r in rows),
            f"{sum(float(r.get('wall_area', 0.0)) for r in rows):.2f}",
            f"{sum(float(r.get('roof_area', 0.0)) for r in rows):.2f}",
            f"{sum(float(r.get('floor_area', 0.0)) for r in rows):.2f}",
            f"{sum(float(r.get('volume', 0.0)) for r in rows):.2f}",
        ])
    return buf.getvalue()


# =========================================================================== host / UI helpers (lazy Qt)

def _get_selection(api) -> tuple[list[int], list[int]]:
    win = getattr(api, "window", None)
    if win is not None and hasattr(win, "_selection"):
        bids, mids = win._selection()
        return [int(i) for i in bids], [int(i) for i in mids]
    bids = [int(b.id) for b in api.selected_buildings()] if hasattr(api, "selected_buildings") else []
    mids = [int(m.id) for m in api.selected_models()] if hasattr(api, "selected_models") else []
    return bids, mids


def _set_selection(api, bids: Iterable[int], mids: Iterable[int]) -> None:
    win = getattr(api, "window", None)
    bset = {int(i) for i in bids}
    mset = {int(i) for i in mids}
    if win is not None and hasattr(win, "_set_selection"):
        win._set_selection(bset, mset)
        plotter = getattr(win, "plotter", None)
        if plotter is not None and hasattr(plotter, "render"):
            plotter.render()
    elif win is not None and hasattr(win, "selected_models"):
        win.selected_models = mset


def _refresh_after_edit(api, select_bids: list[int] | None = None, select_mids: list[int] | None = None) -> None:
    win = getattr(api, "window", None)
    if win is not None and hasattr(win, "_after_model_change"):
        win._after_model_change(select=select_bids)
        if select_mids is not None and hasattr(win, "_set_selection"):
            win._set_selection(set(select_bids or ()), set(select_mids))
        plotter = getattr(win, "plotter", None)
        if plotter is not None and hasattr(plotter, "render"):
            plotter.render()
    elif hasattr(api, "refresh"):
        api.refresh()


def _refresh_guides(api) -> None:
    win = getattr(api, "window", None)
    if win is not None and hasattr(win, "render_guides"):
        win.render_guides(render=True)
    elif hasattr(api, "refresh"):
        api.refresh()


def _hidden_now(api) -> tuple[set[int], set[int]]:
    win = getattr(api, "window", None)
    if win is not None and hasattr(win, "_hidden_now"):
        hb, hm = win._hidden_now()
        return set(hb), set(hm)
    prj = getattr(api, "project", None)
    if prj is not None and hasattr(prj, "hidden_items"):
        return prj.hidden_items()
    return set(), set()


def _prompt_grid_params(parent) -> tuple[int, int, float, float] | None:
    from PySide6 import QtWidgets

    dlg = QtWidgets.QDialog(parent)
    dlg.setWindowTitle("1001bit — Rectangular Array Grid")
    form = QtWidgets.QFormLayout(dlg)

    rows_sb = QtWidgets.QSpinBox(dlg)
    rows_sb.setRange(1, 50)
    rows_sb.setValue(2)
    cols_sb = QtWidgets.QSpinBox(dlg)
    cols_sb.setRange(1, 50)
    cols_sb.setValue(3)
    dx_sb = QtWidgets.QDoubleSpinBox(dlg)
    dx_sb.setRange(-10000.0, 10000.0)
    dx_sb.setDecimals(2)
    dx_sb.setSuffix(" m")
    dx_sb.setValue(12.0)
    dy_sb = QtWidgets.QDoubleSpinBox(dlg)
    dy_sb.setRange(-10000.0, 10000.0)
    dy_sb.setDecimals(2)
    dy_sb.setSuffix(" m")
    dy_sb.setValue(12.0)

    form.addRow("Rows (Y):", rows_sb)
    form.addRow("Columns (X):", cols_sb)
    form.addRow("Column spacing dX:", dx_sb)
    form.addRow("Row spacing dY:", dy_sb)

    buttons = QtWidgets.QDialogButtonBox(
        QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
        dlg,
    )
    buttons.accepted.connect(dlg.accept)
    buttons.rejected.connect(dlg.reject)
    form.addRow(buttons)

    if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
        return None
    return rows_sb.value(), cols_sb.value(), dx_sb.value(), dy_sb.value()


def _prompt_louvres_params(parent, n_walls: int) -> tuple[int, int, float, float, str] | None:
    from PySide6 import QtWidgets

    dlg = QtWidgets.QDialog(parent)
    dlg.setWindowTitle("1001bit — Wall Shading Louvres")
    form = QtWidgets.QFormLayout(dlg)

    wall_sb = QtWidgets.QSpinBox(dlg)
    wall_sb.setRange(0, max(0, n_walls - 1))
    wall_sb.setValue(0)
    count_sb = QtWidgets.QSpinBox(dlg)
    count_sb.setRange(1, 200)
    count_sb.setValue(10)
    depth_sb = QtWidgets.QDoubleSpinBox(dlg)
    depth_sb.setRange(0.02, 5.0)
    depth_sb.setDecimals(3)
    depth_sb.setSuffix(" m")
    depth_sb.setValue(0.25)
    thick_sb = QtWidgets.QDoubleSpinBox(dlg)
    thick_sb.setRange(0.005, 1.0)
    thick_sb.setDecimals(3)
    thick_sb.setSuffix(" m")
    thick_sb.setValue(0.04)
    orient_cb = QtWidgets.QComboBox(dlg)
    orient_cb.addItems(["vertical", "horizontal"])

    form.addRow("Wall edge index:", wall_sb)
    form.addRow("Louvre count:", count_sb)
    form.addRow("Projection depth:", depth_sb)
    form.addRow("Blade thickness:", thick_sb)
    form.addRow("Orientation:", orient_cb)

    buttons = QtWidgets.QDialogButtonBox(
        QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
        dlg,
    )
    buttons.accepted.connect(dlg.accept)
    buttons.rejected.connect(dlg.reject)
    form.addRow(buttons)

    if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
        return None
    return (
        wall_sb.value(),
        count_sb.value(),
        depth_sb.value(),
        thick_sb.value(),
        orient_cb.currentText(),
    )


def _prompt_cleanup3_params(parent) -> tuple[bool, float, float] | None:
    from PySide6 import QtWidgets

    dlg = QtWidgets.QDialog(parent)
    dlg.setWindowTitle("CleanUp³ — Model Cleanup")
    form = QtWidgets.QFormLayout(dlg)

    purge_cb = QtWidgets.QCheckBox("Purge unused components and tags", dlg)
    purge_cb.setChecked(True)
    tol_sb = QtWidgets.QDoubleSpinBox(dlg)
    tol_sb.setRange(0.0, 5.0)
    tol_sb.setDecimals(3)
    tol_sb.setSingleStep(0.01)
    tol_sb.setSuffix(" m")
    tol_sb.setValue(0.01)
    area_sb = QtWidgets.QDoubleSpinBox(dlg)
    area_sb.setRange(0.0, 100.0)
    area_sb.setDecimals(3)
    area_sb.setSingleStep(0.05)
    area_sb.setSuffix(" m²")
    area_sb.setValue(0.05)

    form.addRow(purge_cb)
    form.addRow("Simplify collinear tolerance:", tol_sb)
    form.addRow("Remove buildings smaller than:", area_sb)

    buttons = QtWidgets.QDialogButtonBox(
        QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
        dlg,
    )
    buttons.accepted.connect(dlg.accept)
    buttons.rejected.connect(dlg.reject)
    form.addRow(buttons)

    if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
        return None
    return purge_cb.isChecked(), tol_sb.value(), area_sb.value()


def _show_takeoff_dialog(parent, rows: list[dict], api) -> None:
    from PySide6 import QtCore, QtWidgets

    dlg = QtWidgets.QDialog(parent)
    dlg.setObjectName("MaterialTakeoffDialog")
    dlg.setWindowTitle("Material Area & Volume Takeoff")
    dlg.resize(700, 380)

    layout = QtWidgets.QVBoxLayout(dlg)
    table = QtWidgets.QTableWidget(len(rows), 6, dlg)
    table.setHorizontalHeaderLabels(
        ["Material", "Buildings", "Wall Area (m²)", "Roof Area (m²)", "Floor Area (m²)", "Volume (m³)"]
    )
    table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
    table.verticalHeader().setVisible(False)

    for r_idx, row in enumerate(rows):
        vals = [
            str(row.get("material", "")),
            str(int(row.get("count", 0))),
            f"{float(row.get('wall_area', 0.0)):,.2f}",
            f"{float(row.get('roof_area', 0.0)):,.2f}",
            f"{float(row.get('floor_area', 0.0)):,.2f}",
            f"{float(row.get('volume', 0.0)):,.2f}",
        ]
        for c_idx, txt in enumerate(vals):
            item = QtWidgets.QTableWidgetItem(txt)
            if c_idx > 0:
                item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)
            table.setItem(r_idx, c_idx, item)

    table.resizeColumnsToContents()
    table.horizontalHeader().setStretchLastSection(True)
    layout.addWidget(table)

    tot_b = sum(int(r.get("count", 0)) for r in rows)
    tot_w = sum(float(r.get("wall_area", 0.0)) for r in rows)
    tot_r = sum(float(r.get("roof_area", 0.0)) for r in rows)
    tot_f = sum(float(r.get("floor_area", 0.0)) for r in rows)
    tot_v = sum(float(r.get("volume", 0.0)) for r in rows)
    summary = QtWidgets.QLabel(
        f"Total: {tot_b} building(s) · Walls {tot_w:,.2f} m² · Roof {tot_r:,.2f} m² · "
        f"Floor {tot_f:,.2f} m² · Volume {tot_v:,.2f} m³",
        dlg,
    )
    layout.addWidget(summary)

    btn_row = QtWidgets.QHBoxLayout()
    copy_btn = QtWidgets.QPushButton("Copy CSV", dlg)
    close_btn = QtWidgets.QPushButton("Close", dlg)
    btn_row.addWidget(copy_btn)
    btn_row.addStretch(1)
    btn_row.addWidget(close_btn)
    layout.addLayout(btn_row)

    csv_text = format_takeoff_csv(rows)

    def _copy_csv(*_args):
        cb = QtWidgets.QApplication.clipboard()
        if cb is not None:
            cb.setText(csv_text)
        api.notify("Material takeoff CSV copied to clipboard.")

    copy_btn.clicked.connect(_copy_csv)
    close_btn.clicked.connect(dlg.close)

    if parent is not None:
        setattr(parent, "_takeoff_dialog", dlg)
    dlg.show()
    dlg.raise_()


# =========================================================================== plugin registration functions

def _register_solid_inspector(api) -> None:
    def _check(*_args):
        win = api.window
        if win is not None and hasattr(win, "check_solid"):
            win.check_solid()
        else:
            api.notify("Solid Inspector: Check Solid is unavailable in headless mode.")

    def _fix(*_args):
        win = api.window
        if win is not None and hasattr(win, "fix_solid"):
            win.fix_solid()
        else:
            api.notify("Solid Inspector: Fix Solid is unavailable in headless mode.")

    api.add_menu_item(
        "Check Solid",
        _check,
        submenu="Solid Inspector",
        tooltip="Inspect the selected building or model for open or non-manifold edges.",
    )
    api.add_menu_item(
        "Fix Solid",
        _fix,
        submenu="Solid Inspector",
        tooltip="Attempt to automatically repair open edges on the selected 3D model.",
    )


def _register_round_corner(api) -> None:
    def _round(*_args):
        win = api.window
        if win is not None and hasattr(win, "start_round"):
            win.start_round()
        else:
            api.notify("RoundCorner requires an active 3D window.")

    api.add_menu_item(
        "Round / Bevel Selected Buildings",
        _round,
        submenu="RoundCorner",
        tooltip="Round or bevel corners and roof edges on selected buildings.",
    )


def _register_pipe_and_path(api) -> None:
    def _pipe(*_args):
        win = api.window
        if win is not None and hasattr(win, "set_mode"):
            win.set_mode("pipe")
        else:
            api.notify("Pipe Along Path requires an active 3D window.")

    def _copypath(*_args):
        win = api.window
        if win is not None and hasattr(win, "set_mode"):
            win.set_mode("copypath")
        else:
            api.notify("Copy Along Path requires an active 3D window.")

    api.add_menu_item(
        "Pipe Along Path",
        _pipe,
        submenu="Pipe & Path Tools",
        tooltip="Sweep a round pipe along a clicked 3D path.",
    )
    api.add_menu_item(
        "Copy Along Path",
        _copypath,
        submenu="Pipe & Path Tools",
        tooltip="Distribute copies of selected buildings or models along a path.",
    )


def _register_curtain_lattice(api) -> None:
    def _curtain(*_args):
        win = api.window
        if win is not None and hasattr(win, "set_mode"):
            win.set_mode("curtain")
        else:
            api.notify("Curtain Wall requires an active 3D window.")

    def _lattice(*_args):
        win = api.window
        if win is not None and hasattr(win, "set_mode"):
            win.set_mode("lattice")
        else:
            api.notify("Lattice requires an active 3D window.")

    api.add_menu_item(
        "Curtain Wall",
        _curtain,
        submenu="Curtain Wall & Lattice",
        tooltip="Cover a building wall with parametric mullions and glass panes.",
    )
    api.add_menu_item(
        "Lattice",
        _lattice,
        submenu="Curtain Wall & Lattice",
        tooltip="Build a parametric square or diagonal bar lattice on a building face.",
    )


def _parse_tokens(arg: str) -> list[str]:
    return [tok for tok in str(arg or "").replace(",", " ").split() if tok]


def _register_bits_1001(api) -> None:
    def _run_array_grid(arg: str = "", *, interactive: bool = False):
        prj = api.project
        if prj is None:
            return
        bids, mids = _get_selection(api)
        if not bids and not mids:
            api.notify("1001bit Array Grid: select at least one building or model first.")
            return
        tokens = _parse_tokens(arg)
        if len(tokens) >= 4:
            try:
                rows, cols = int(tokens[0]), int(tokens[1])
                dx, dy = float(tokens[2]), float(tokens[3])
            except ValueError:
                api.notify("Usage: ARRAYGRID <rows> <cols> <dx> <dy>")
                return
        elif interactive and api.window is not None:
            params = _prompt_grid_params(api.window)
            if params is None:
                return
            rows, cols, dx, dy = params
        else:
            rows, cols, dx, dy = 2, 2, 12.0, 12.0
        try:
            new_b, new_m = array_grid_selection(prj, bids, mids, rows, cols, dx, dy)
        except ValueError as exc:
            api.notify(str(exc))
            return
        _refresh_after_edit(api, select_bids=new_b, select_mids=new_m)
        api.notify(
            f"1001bit Array Grid ({rows}×{cols}): created {len(new_b)} building(s) and {len(new_m)} model(s) "
            "(Ctrl+Z to undo)"
        )

    def _run_divide_edges(arg: str = "", *, interactive: bool = False):
        prj = api.project
        if prj is None:
            return
        bids, _mids = _get_selection(api)
        if not bids:
            api.notify("1001bit Divide Edges: select at least one building first.")
            return
        tokens = _parse_tokens(arg)
        if tokens:
            try:
                segments = int(tokens[0])
            except ValueError:
                api.notify("Usage: DIVIDEEDGE <segments>")
                return
        elif interactive and api.window is not None:
            from PySide6 import QtWidgets

            segments, ok = QtWidgets.QInputDialog.getInt(
                api.window,
                "1001bit — Divide Building Edges",
                "Equal segments per wall edge:",
                4,
                2,
                100,
                1,
            )
            if not ok:
                return
        else:
            segments = 4
        try:
            added = divide_building_edges(prj, bids, segments=segments)
        except ValueError as exc:
            api.notify(str(exc))
            return
        _refresh_guides(api)
        api.notify(f"1001bit Divide Edges: added {added} guide point(s) (Ctrl+Z to undo)")

    def _run_louvres(arg: str = "", *, interactive: bool = False):
        prj = api.project
        if prj is None:
            return
        bids, _mids = _get_selection(api)
        if not bids:
            api.notify("1001bit Louvres: select a building first.")
            return
        b = prj.building(bids[0])
        if b is None:
            return
        n_walls = max(1, len(b.polygon.exterior.coords) - 1)
        tokens = _parse_tokens(arg)
        wall_index, count, depth, thickness, orientation = 0, 10, 0.25, 0.04, "vertical"
        if tokens:
            try:
                if len(tokens) >= 1:
                    wall_index = int(tokens[0])
                if len(tokens) >= 2:
                    count = int(tokens[1])
                if len(tokens) >= 3:
                    depth = float(tokens[2])
                if len(tokens) >= 4:
                    thickness = float(tokens[3])
                if len(tokens) >= 5:
                    orientation = tokens[4].lower()
            except ValueError:
                api.notify("Usage: LOUVRES [wall_idx count depth thickness vertical|horizontal]")
                return
        elif interactive and api.window is not None:
            params = _prompt_louvres_params(api.window, n_walls)
            if params is None:
                return
            wall_index, count, depth, thickness, orientation = params
        try:
            parts = build_wall_louvres_mesh(
                b,
                wall_index=wall_index,
                count=count,
                depth=depth,
                thickness=thickness,
                orientation=orientation,
            )
        except ValueError as exc:
            api.notify(str(exc))
            return
        prj.checkpoint()
        m = prj._add_geo_model(f"Louvres (Wall {wall_index + 1})", parts, "builtin:louvres")
        prj.attach_model(m.id, b.id)
        _refresh_after_edit(api, select_bids=[], select_mids=[m.id])
        api.notify(f"1001bit Louvres: added {count} {orientation} fin(s) on wall #{wall_index + 1} (Ctrl+Z to undo)")

    def _run_drop_ground(arg: str = ""):
        prj = api.project
        if prj is None:
            return
        bids, mids = _get_selection(api)
        if not bids and not mids:
            api.notify("1001bit Drop to Ground: select buildings or models first.")
            return
        moved = drop_selection_to_ground(prj, bids, mids)
        if moved:
            _refresh_after_edit(api, select_bids=bids, select_mids=mids)
            api.notify(f"Dropped {moved} item(s) onto ground (Ctrl+Z to undo)")
        else:
            api.notify("Selected item(s) are already at ground elevation (or locked).")

    def _run_sunshade(arg: str = "", *, interactive: bool = False):
        prj = api.project
        if prj is None:
            return
        width, depth, thickness, side_fins, fin_drop = 1.8, 0.65, 0.10, True, 0.40
        tokens = _parse_tokens(arg)
        if tokens:
            try:
                if len(tokens) >= 1:
                    width = float(tokens[0])
                if len(tokens) >= 2:
                    depth = float(tokens[1])
                if len(tokens) >= 3:
                    thickness = float(tokens[2])
                if len(tokens) >= 4:
                    side_fins = tokens[3].lower() not in ("0", "false", "no", "off")
                if len(tokens) >= 5:
                    fin_drop = float(tokens[4])
            except ValueError:
                api.notify("Usage: SUNSHADE [width depth thickness side_fins fin_drop]")
                return
        elif interactive and api.window is not None:
            params = _prompt_sunshade_params(api.window)
            if params is None:
                return
            width, depth, thickness, side_fins, fin_drop = params
        try:
            parts = build_sunshade_mesh(
                width=width,
                depth=depth,
                thickness=thickness,
                side_fins=side_fins,
                fin_drop=fin_drop,
            )
        except ValueError as exc:
            api.notify(str(exc))
            return
        prj.checkpoint()
        m = prj._add_geo_model(f"Sunshade ({width:.2f}×{depth:.2f}m)", parts, "builtin:sunshade")
        _refresh_after_edit(api, select_bids=[], select_mids=[m.id])
        api.notify(f"1001bit Sunshade: created {width:.2f}×{depth:.2f} m canopy (Ctrl+Z to undo)")

    def _run_jali(arg: str = "", *, interactive: bool = False):
        prj = api.project
        if prj is None:
            return
        width, height, thickness, pattern, cell_size = 2.0, 2.4, 0.05, "grid", 0.25
        tokens = _parse_tokens(arg)
        if tokens:
            try:
                if len(tokens) >= 1:
                    width = float(tokens[0])
                if len(tokens) >= 2:
                    height = float(tokens[1])
                if len(tokens) >= 3:
                    thickness = float(tokens[2])
                if len(tokens) >= 4:
                    pattern = tokens[3].lower()
                if len(tokens) >= 5:
                    cell_size = float(tokens[4])
            except ValueError:
                api.notify("Usage: JALI [width height thickness grid|diamond|slats cell_size]")
                return
        elif interactive and api.window is not None:
            params = _prompt_jali_params(api.window)
            if params is None:
                return
            width, height, thickness, pattern, cell_size = params
        try:
            parts = build_jali_screen_mesh(
                width=width,
                height=height,
                thickness=thickness,
                pattern=pattern,
                cell_size=cell_size,
            )
        except ValueError as exc:
            api.notify(str(exc))
            return
        prj.checkpoint()
        m = prj._add_geo_model(f"Jali Screen ({pattern})", parts, f"builtin:jali:{pattern}")
        _refresh_after_edit(api, select_bids=[], select_mids=[m.id])
        api.notify(f"1001bit Jali Screen ({pattern}): created {width:.2f}×{height:.2f} m panel (Ctrl+Z to undo)")

    def _run_rafters(arg: str = "", *, interactive: bool = False):
        prj = api.project
        if prj is None:
            return
        span, length, pitch_deg, spacing, rafter_w, rafter_h, purlins = 6.0, 8.0, 25.0, 0.6, 0.06, 0.15, True
        tokens = _parse_tokens(arg)
        if tokens:
            try:
                if len(tokens) >= 1:
                    span = float(tokens[0])
                if len(tokens) >= 2:
                    length = float(tokens[1])
                if len(tokens) >= 3:
                    pitch_deg = float(tokens[2])
                if len(tokens) >= 4:
                    spacing = float(tokens[3])
                if len(tokens) >= 5:
                    purlins = tokens[4].lower() not in ("0", "false", "no", "off")
            except ValueError:
                api.notify("Usage: RAFTERS [span length pitch_deg spacing purlins]")
                return
        elif interactive and api.window is not None:
            params = _prompt_rafters_params(api.window)
            if params is None:
                return
            span, length, pitch_deg, spacing, rafter_w, rafter_h, purlins = params
        try:
            parts = build_roof_rafters_mesh(
                span=span,
                length=length,
                pitch_deg=pitch_deg,
                spacing=spacing,
                rafter_w=rafter_w,
                rafter_h=rafter_h,
                purlins=purlins,
            )
        except ValueError as exc:
            api.notify(str(exc))
            return
        prj.checkpoint()
        m = prj._add_geo_model(f"Roof Rafters ({span:.1f}×{length:.1f}m)", parts, "builtin:rafters")
        _refresh_after_edit(api, select_bids=[], select_mids=[m.id])
        api.notify(
            f"1001bit Roof Rafters: created {span:.1f}×{length:.1f} m frame at {pitch_deg:.1f}° (Ctrl+Z to undo)"
        )

    api.add_menu_item(
        "Rectangular Array Grid…",
        lambda *_a: _run_array_grid(interactive=True),
        submenu="1001bit Tools",
        tooltip="Copy selected buildings or models into a rectangular rows × cols grid.",
    )
    api.add_menu_item(
        "Divide Building Edges…",
        lambda *_a: _run_divide_edges(interactive=True),
        submenu="1001bit Tools",
        tooltip="Place equal-spaced division guide points along selected building edges.",
    )
    api.add_menu_item(
        "Wall Shading Louvres…",
        lambda *_a: _run_louvres(interactive=True),
        submenu="1001bit Tools",
        tooltip="Generate 3D vertical or horizontal shading louvre fins on a building wall.",
    )
    api.add_menu_item(
        "Window/Door Sunshade (Chajja)…",
        lambda *_a: _run_sunshade(interactive=True),
        submenu="1001bit Tools",
        tooltip="Generate a residential exterior window/door sunshade canopy with optional side fins.",
    )
    api.add_menu_item(
        "Perforated Facade Jali Screen…",
        lambda *_a: _run_jali(interactive=True),
        submenu="1001bit Tools",
        tooltip="Generate a perforated decorative facade Jali screen (grid, diamond, or slats).",
    )
    api.add_menu_item(
        "Roof Rafters & Purlins Frame…",
        lambda *_a: _run_rafters(interactive=True),
        submenu="1001bit Tools",
        tooltip="Generate a parametric exposed timber/steel gable roof rafters & purlins framing assembly.",
    )
    api.add_menu_item(
        "Drop Selection to Ground",
        lambda *_a: _run_drop_ground(),
        submenu="1001bit Tools",
        tooltip="Drop selected buildings and models straight down onto terrain/ground Z.",
    )

    api.add_command(
        "ARRAYGRID",
        lambda arg="": _run_array_grid(arg, interactive=False),
        help_text="Copy selected buildings/models in a grid: ARRAYGRID [rows cols dx dy]",
    )
    api.add_command(
        "DIVIDEEDGE",
        lambda arg="": _run_divide_edges(arg, interactive=False),
        help_text="Place division guide points along selected building edges: DIVIDEEDGE [segments]",
    )
    api.add_command(
        "LOUVRES",
        lambda arg="": _run_louvres(arg, interactive=False),
        help_text="Generate 3D wall louvre fins: LOUVRES [wall_idx count depth thickness vertical|horizontal]",
    )
    api.add_command(
        "SUNSHADE",
        lambda arg="": _run_sunshade(arg, interactive=False),
        help_text="Generate a window/door sunshade canopy: SUNSHADE [width depth thickness side_fins fin_drop]",
    )
    api.add_command(
        "JALI",
        lambda arg="": _run_jali(arg, interactive=False),
        help_text="Generate a perforated facade Jali screen: JALI [width height thickness grid|diamond|slats cell_size]",
    )
    api.add_command(
        "RAFTERS",
        lambda arg="": _run_rafters(arg, interactive=False),
        help_text="Generate roof rafters & purlins frame: RAFTERS [span length pitch_deg spacing purlins]",
    )
    api.add_command(
        "DROPGC",
        lambda arg="": _run_drop_ground(arg),
        help_text="Drop selected buildings and models onto the ground / terrain surface",
    )


def _register_cleanup3(api) -> None:
    def _execute(purge_unused: bool = True, simplify_tol: float = 0.01, remove_tiny_area: float = 0.05):
        prj = api.project
        if prj is None:
            return
        rep = run_cleanup3(
            prj,
            purge_unused=purge_unused,
            simplify_tol=simplify_tol,
            remove_tiny_area=remove_tiny_area,
        )
        total = sum(rep.values())
        if total > 0:
            _refresh_after_edit(api)
            api.notify(
                f"CleanUp³: purged {rep['purged_components']} component(s), {rep['purged_tags']} tag(s); "
                f"simplified {rep['simplified_buildings']} building(s); removed {rep['removed_tiny']} tiny "
                "(Ctrl+Z to undo)"
            )
        else:
            api.notify("CleanUp³: model is already clean.")

    def _menu_cleanup(*_args):
        if api.window is not None:
            params = _prompt_cleanup3_params(api.window)
            if params is None:
                return
            _execute(*params)
        else:
            _execute()

    def _cmd_cleanup(arg: str = ""):
        _execute()

    api.add_menu_item(
        "Clean Up Model…",
        _menu_cleanup,
        submenu="CleanUp³",
        tooltip="Purge unused tags & components, simplify collinear polygon vertices, and remove tiny degenerate footprints.",
    )
    api.add_command(
        "CLEANUP3",
        _cmd_cleanup,
        help_text="Run CleanUp³ (purge unused tags/components, simplify collinear vertices, remove tiny footprints)",
    )


def _register_selection_toys(api) -> None:
    def _invert(arg: str = ""):
        prj = api.project
        if prj is None:
            return
        cur_b, cur_m = _get_selection(api)
        inv_b, inv_m = invert_selection(prj, cur_b, cur_m)
        hb, hm = _hidden_now(api)
        inv_b -= hb
        inv_m -= hm
        _set_selection(api, inv_b, inv_m)
        api.notify(f"Selection inverted: {len(inv_b)} building(s), {len(inv_m)} model(s) selected.")

    def _select_all_buildings(*_args):
        prj = api.project
        if prj is None:
            return
        hb, _ = _hidden_now(api)
        bids = {b.id for b in prj.buildings} - hb
        _set_selection(api, bids, set())
        api.notify(f"Selected all {len(bids)} visible building(s).")

    def _select_all_models(*_args):
        prj = api.project
        if prj is None:
            return
        _, hm = _hidden_now(api)
        mids = {m.id for m in prj.models} - hm
        _set_selection(api, set(), mids)
        api.notify(f"Selected all {len(mids)} visible model(s).")

    def _deselect_locked(*_args):
        prj = api.project
        if prj is None:
            return
        cur_b, cur_m = _get_selection(api)
        lb, lm = prj.locked_items()
        new_b = set(cur_b) - lb
        new_m = set(cur_m) - lm
        removed = (len(cur_b) - len(new_b)) + (len(cur_m) - len(new_m))
        _set_selection(api, new_b, new_m)
        api.notify(f"Deselected {removed} locked item(s); {len(new_b) + len(new_m)} remaining.")

    api.add_menu_item(
        "Invert Selection",
        lambda *_a: _invert(),
        submenu="Selection Toys",
        tooltip="Flip the current building and model selection across all visible items.",
    )
    api.add_menu_item(
        "Select All Buildings",
        _select_all_buildings,
        submenu="Selection Toys",
        tooltip="Select every visible building in the project.",
    )
    api.add_menu_item(
        "Select All Models",
        _select_all_models,
        submenu="Selection Toys",
        tooltip="Select every visible 3D model in the project.",
    )
    api.add_menu_item(
        "Deselect Locked",
        _deselect_locked,
        submenu="Selection Toys",
        tooltip="Remove locked buildings and models from the current selection.",
    )
    api.add_command(
        "INVERTSEL",
        _invert,
        help_text="Invert the current building and model selection",
    )


def _register_material_takeoff(api) -> None:
    def _run_takeoff(arg: str = ""):
        prj = api.project
        if prj is None:
            return
        bids, _mids = _get_selection(api)
        rows = compute_material_takeoff(prj, bids=bids if bids else None)
        tot_w = sum(float(r["wall_area"]) for r in rows)
        tot_r = sum(float(r["roof_area"]) for r in rows)
        tot_f = sum(float(r["floor_area"]) for r in rows)
        tot_v = sum(float(r["volume"]) for r in rows)
        api.notify(
            f"Material Takeoff: {len(rows)} material group(s) · Walls {tot_w:,.1f} m² · "
            f"Roof {tot_r:,.1f} m² · Floor {tot_f:,.1f} m² · Volume {tot_v:,.1f} m³"
        )
        if api.window is not None:
            try:
                _show_takeoff_dialog(api.window, rows, api)
            except Exception:
                pass

    api.add_menu_item(
        "Area & Volume by Material…",
        lambda *_a: _run_takeoff(),
        submenu="Material Takeoff",
        tooltip="Calculate wall, roof, floor areas (m²) and volumes (m³) grouped by material with CSV export.",
    )
    api.add_command(
        "TAKEOFF",
        _run_takeoff,
        help_text="Compute Material Area & Volume takeoff table (m² / m³) for selected or all visible buildings",
    )


# =========================================================================== additional lazy-Qt dialogs


def _prompt_sunshade_params(parent) -> tuple[float, float, float, bool, float] | None:
    from PySide6 import QtWidgets

    dlg = QtWidgets.QDialog(parent)
    dlg.setWindowTitle("1001bit — Window/Door Sunshade (Chajja)")
    form = QtWidgets.QFormLayout(dlg)

    w_sb = QtWidgets.QDoubleSpinBox(dlg)
    w_sb.setRange(0.2, 20.0); w_sb.setDecimals(2); w_sb.setSuffix(" m"); w_sb.setValue(1.80)
    d_sb = QtWidgets.QDoubleSpinBox(dlg)
    d_sb.setRange(0.1, 5.0); d_sb.setDecimals(2); d_sb.setSuffix(" m"); d_sb.setValue(0.65)
    t_sb = QtWidgets.QDoubleSpinBox(dlg)
    t_sb.setRange(0.02, 0.6); t_sb.setDecimals(2); t_sb.setSuffix(" m"); t_sb.setValue(0.10)
    fins_cb = QtWidgets.QCheckBox("Include vertical side fins", dlg)
    fins_cb.setChecked(True)
    drop_sb = QtWidgets.QDoubleSpinBox(dlg)
    drop_sb.setRange(0.05, 3.0); drop_sb.setDecimals(2); drop_sb.setSuffix(" m"); drop_sb.setValue(0.40)

    form.addRow("Width:", w_sb)
    form.addRow("Projection depth:", d_sb)
    form.addRow("Slab thickness:", t_sb)
    form.addRow(fins_cb)
    form.addRow("Side fin drop:", drop_sb)

    buttons = QtWidgets.QDialogButtonBox(
        QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel, dlg
    )
    buttons.accepted.connect(dlg.accept)
    buttons.rejected.connect(dlg.reject)
    form.addRow(buttons)
    if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
        return None
    return w_sb.value(), d_sb.value(), t_sb.value(), fins_cb.isChecked(), drop_sb.value()


def _prompt_jali_params(parent) -> tuple[float, float, float, str, float] | None:
    from PySide6 import QtWidgets

    dlg = QtWidgets.QDialog(parent)
    dlg.setWindowTitle("1001bit — Perforated Facade Jali Screen")
    form = QtWidgets.QFormLayout(dlg)

    w_sb = QtWidgets.QDoubleSpinBox(dlg)
    w_sb.setRange(0.3, 25.0); w_sb.setDecimals(2); w_sb.setSuffix(" m"); w_sb.setValue(2.00)
    h_sb = QtWidgets.QDoubleSpinBox(dlg)
    h_sb.setRange(0.3, 25.0); h_sb.setDecimals(2); h_sb.setSuffix(" m"); h_sb.setValue(2.40)
    t_sb = QtWidgets.QDoubleSpinBox(dlg)
    t_sb.setRange(0.01, 0.5); t_sb.setDecimals(3); t_sb.setSuffix(" m"); t_sb.setValue(0.05)
    pat_cb = QtWidgets.QComboBox(dlg)
    pat_cb.addItems(["grid", "diamond", "slats"])
    cs_sb = QtWidgets.QDoubleSpinBox(dlg)
    cs_sb.setRange(0.05, 2.0); cs_sb.setDecimals(2); cs_sb.setSuffix(" m"); cs_sb.setValue(0.25)

    form.addRow("Width:", w_sb)
    form.addRow("Height:", h_sb)
    form.addRow("Thickness:", t_sb)
    form.addRow("Pattern:", pat_cb)
    form.addRow("Cell size:", cs_sb)

    buttons = QtWidgets.QDialogButtonBox(
        QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel, dlg
    )
    buttons.accepted.connect(dlg.accept)
    buttons.rejected.connect(dlg.reject)
    form.addRow(buttons)
    if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
        return None
    return w_sb.value(), h_sb.value(), t_sb.value(), pat_cb.currentText(), cs_sb.value()


def _prompt_rafters_params(parent) -> tuple[float, float, float, float, float, float, bool] | None:
    from PySide6 import QtWidgets

    dlg = QtWidgets.QDialog(parent)
    dlg.setWindowTitle("1001bit — Roof Rafters & Purlins Frame")
    form = QtWidgets.QFormLayout(dlg)

    sp_sb = QtWidgets.QDoubleSpinBox(dlg)
    sp_sb.setRange(1.0, 50.0); sp_sb.setDecimals(2); sp_sb.setSuffix(" m"); sp_sb.setValue(6.00)
    ln_sb = QtWidgets.QDoubleSpinBox(dlg)
    ln_sb.setRange(1.0, 80.0); ln_sb.setDecimals(2); ln_sb.setSuffix(" m"); ln_sb.setValue(8.00)
    pt_sb = QtWidgets.QDoubleSpinBox(dlg)
    pt_sb.setRange(0.0, 65.0); pt_sb.setDecimals(1); pt_sb.setSuffix("°"); pt_sb.setValue(25.0)
    sc_sb = QtWidgets.QDoubleSpinBox(dlg)
    sc_sb.setRange(0.2, 3.0); sc_sb.setDecimals(2); sc_sb.setSuffix(" m"); sc_sb.setValue(0.60)
    rw_sb = QtWidgets.QDoubleSpinBox(dlg)
    rw_sb.setRange(0.02, 0.30); rw_sb.setDecimals(3); rw_sb.setSuffix(" m"); rw_sb.setValue(0.06)
    rh_sb = QtWidgets.QDoubleSpinBox(dlg)
    rh_sb.setRange(0.05, 0.60); rh_sb.setDecimals(3); rh_sb.setSuffix(" m"); rh_sb.setValue(0.15)
    pur_cb = QtWidgets.QCheckBox("Include roof purlins", dlg)
    pur_cb.setChecked(True)

    form.addRow("Roof span (X):", sp_sb)
    form.addRow("Roof length (Y):", ln_sb)
    form.addRow("Roof pitch:", pt_sb)
    form.addRow("Rafter spacing:", sc_sb)
    form.addRow("Rafter width:", rw_sb)
    form.addRow("Rafter depth:", rh_sb)
    form.addRow(pur_cb)

    buttons = QtWidgets.QDialogButtonBox(
        QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel, dlg
    )
    buttons.accepted.connect(dlg.accept)
    buttons.rejected.connect(dlg.reject)
    form.addRow(buttons)
    if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
        return None
    return sp_sb.value(), ln_sb.value(), pt_sb.value(), sc_sb.value(), rw_sb.value(), rh_sb.value(), pur_cb.isChecked()


def _prompt_jpp_params(parent) -> tuple[float, str, bool] | None:
    from PySide6 import QtWidgets

    dlg = QtWidgets.QDialog(parent)
    dlg.setWindowTitle("Joint Push Pull — Normal Offset")
    form = QtWidgets.QFormLayout(dlg)

    dist_sb = QtWidgets.QDoubleSpinBox(dlg)
    dist_sb.setRange(-50.0, 50.0); dist_sb.setDecimals(3); dist_sb.setSuffix(" m"); dist_sb.setValue(0.50)
    scope_cb = QtWidgets.QComboBox(dlg)
    scope_cb.addItems(["walls", "roof", "non_floor", "all"])
    sides_cb = QtWidgets.QCheckBox("Force new side walls on all boundary edges", dlg)

    form.addRow("Offset distance:", dist_sb)
    form.addRow("Target faces:", scope_cb)
    form.addRow(sides_cb)

    buttons = QtWidgets.QDialogButtonBox(
        QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel, dlg
    )
    buttons.accepted.connect(dlg.accept)
    buttons.rejected.connect(dlg.reject)
    form.addRow(buttons)
    if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
        return None
    return dist_sb.value(), scope_cb.currentText(), sides_cb.isChecked()


def _prompt_vpp_params(parent) -> tuple[float, float, float, str] | None:
    from PySide6 import QtWidgets

    dlg = QtWidgets.QDialog(parent)
    dlg.setWindowTitle("Joint Push Pull — Vector Push-Pull")
    form = QtWidgets.QFormLayout(dlg)

    vx_sb = QtWidgets.QDoubleSpinBox(dlg)
    vx_sb.setRange(-100.0, 100.0); vx_sb.setDecimals(3); vx_sb.setSuffix(" m"); vx_sb.setValue(0.0)
    vy_sb = QtWidgets.QDoubleSpinBox(dlg)
    vy_sb.setRange(-100.0, 100.0); vy_sb.setDecimals(3); vy_sb.setSuffix(" m"); vy_sb.setValue(0.0)
    vz_sb = QtWidgets.QDoubleSpinBox(dlg)
    vz_sb.setRange(-100.0, 100.0); vz_sb.setDecimals(3); vz_sb.setSuffix(" m"); vz_sb.setValue(1.0)
    scope_cb = QtWidgets.QComboBox(dlg)
    scope_cb.addItems(["roof", "walls", "non_floor", "all"])

    form.addRow("Vector dX:", vx_sb)
    form.addRow("Vector dY:", vy_sb)
    form.addRow("Vector dZ:", vz_sb)
    form.addRow("Target faces:", scope_cb)

    buttons = QtWidgets.QDialogButtonBox(
        QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel, dlg
    )
    buttons.accepted.connect(dlg.accept)
    buttons.rejected.connect(dlg.reject)
    form.addRow(buttons)
    if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
        return None
    return vx_sb.value(), vy_sb.value(), vz_sb.value(), scope_cb.currentText()


def _prompt_thicken_params(parent) -> tuple[float, str, bool] | None:
    from PySide6 import QtWidgets

    dlg = QtWidgets.QDialog(parent)
    dlg.setWindowTitle("Joint Push Pull — Shell / Thicken Solid")
    form = QtWidgets.QFormLayout(dlg)

    t_sb = QtWidgets.QDoubleSpinBox(dlg)
    t_sb.setRange(0.02, 5.0); t_sb.setDecimals(3); t_sb.setSuffix(" m"); t_sb.setValue(0.25)
    dir_cb = QtWidgets.QComboBox(dlg)
    dir_cb.addItems(["inward", "outward", "both"])
    open_cb = QtWidgets.QCheckBox("Open bottom (hollow wall/roof shell)", dlg)
    open_cb.setChecked(True)

    form.addRow("Shell thickness:", t_sb)
    form.addRow("Offset direction:", dir_cb)
    form.addRow(open_cb)

    buttons = QtWidgets.QDialogButtonBox(
        QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel, dlg
    )
    buttons.accepted.connect(dlg.accept)
    buttons.rejected.connect(dlg.reject)
    form.addRow(buttons)
    if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
        return None
    return t_sb.value(), dir_cb.currentText(), open_cb.isChecked()


def _prompt_randomize_params(parent) -> tuple[float, float, float, float, int | None] | None:
    from PySide6 import QtWidgets

    dlg = QtWidgets.QDialog(parent)
    dlg.setWindowTitle("JHS Powerbar — Randomize Scale & Rotation")
    form = QtWidgets.QFormLayout(dlg)

    smin_sb = QtWidgets.QDoubleSpinBox(dlg)
    smin_sb.setRange(0.1, 10.0); smin_sb.setDecimals(2); smin_sb.setValue(0.85)
    smax_sb = QtWidgets.QDoubleSpinBox(dlg)
    smax_sb.setRange(0.1, 10.0); smax_sb.setDecimals(2); smax_sb.setValue(1.15)
    ymin_sb = QtWidgets.QDoubleSpinBox(dlg)
    ymin_sb.setRange(-360.0, 360.0); ymin_sb.setDecimals(1); ymin_sb.setSuffix("°"); ymin_sb.setValue(0.0)
    ymax_sb = QtWidgets.QDoubleSpinBox(dlg)
    ymax_sb.setRange(-360.0, 360.0); ymax_sb.setDecimals(1); ymax_sb.setSuffix("°"); ymax_sb.setValue(360.0)
    seed_sb = QtWidgets.QSpinBox(dlg)
    seed_sb.setRange(-1, 999999); seed_sb.setSpecialValueText("Random"); seed_sb.setValue(-1)

    form.addRow("Scale min:", smin_sb)
    form.addRow("Scale max:", smax_sb)
    form.addRow("Yaw min:", ymin_sb)
    form.addRow("Yaw max:", ymax_sb)
    form.addRow("Seed (-1 = random):", seed_sb)

    buttons = QtWidgets.QDialogButtonBox(
        QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel, dlg
    )
    buttons.accepted.connect(dlg.accept)
    buttons.rejected.connect(dlg.reject)
    form.addRow(buttons)
    if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
        return None
    seed_val = None if seed_sb.value() < 0 else seed_sb.value()
    return smin_sb.value(), smax_sb.value(), ymin_sb.value(), ymax_sb.value(), seed_val


def _prompt_mirror_params(parent) -> tuple[str, bool, float] | None:
    from PySide6 import QtWidgets

    dlg = QtWidgets.QDialog(parent)
    dlg.setWindowTitle("JHS Powerbar — Mirror About Plane")
    form = QtWidgets.QFormLayout(dlg)

    axis_cb = QtWidgets.QComboBox(dlg)
    axis_cb.addItems(["x", "y", "z"])
    copy_cb = QtWidgets.QCheckBox("Keep original (make mirrored copy)", dlg)
    copy_cb.setChecked(True)
    orig_sb = QtWidgets.QDoubleSpinBox(dlg)
    orig_sb.setRange(-10000.0, 10000.0); orig_sb.setDecimals(2); orig_sb.setSuffix(" m"); orig_sb.setValue(0.0)

    form.addRow("Mirror axis:", axis_cb)
    form.addRow("Plane coordinate:", orig_sb)
    form.addRow(copy_cb)

    buttons = QtWidgets.QDialogButtonBox(
        QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel, dlg
    )
    buttons.accepted.connect(dlg.accept)
    buttons.rejected.connect(dlg.reject)
    form.addRow(buttons)
    if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
        return None
    return axis_cb.currentText(), copy_cb.isChecked(), orig_sb.value()


def _prompt_extrude_vec_params(parent) -> tuple[float, float, float] | None:
    from PySide6 import QtWidgets

    dlg = QtWidgets.QDialog(parent)
    dlg.setWindowTitle("JHS Powerbar — Extrude Footprint Along Vector")
    form = QtWidgets.QFormLayout(dlg)

    vx_sb = QtWidgets.QDoubleSpinBox(dlg)
    vx_sb.setRange(-50.0, 50.0); vx_sb.setDecimals(2); vx_sb.setSuffix(" m"); vx_sb.setValue(0.80)
    vy_sb = QtWidgets.QDoubleSpinBox(dlg)
    vy_sb.setRange(-50.0, 50.0); vy_sb.setDecimals(2); vy_sb.setSuffix(" m"); vy_sb.setValue(0.00)
    vz_sb = QtWidgets.QDoubleSpinBox(dlg)
    vz_sb.setRange(-50.0, 50.0); vz_sb.setDecimals(2); vz_sb.setSuffix(" m"); vz_sb.setValue(3.50)

    form.addRow("Vector dX:", vx_sb)
    form.addRow("Vector dY:", vy_sb)
    form.addRow("Vector dZ:", vz_sb)

    buttons = QtWidgets.QDialogButtonBox(
        QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel, dlg
    )
    buttons.accepted.connect(dlg.accept)
    buttons.rejected.connect(dlg.reject)
    form.addRow(buttons)
    if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
        return None
    return vx_sb.value(), vy_sb.value(), vz_sb.value()


def _prompt_kitchen_params(parent) -> dict | None:
    from PySide6 import QtWidgets

    dlg = QtWidgets.QDialog(parent)
    dlg.setWindowTitle("Kitchen & Interior — Modular Kitchen Builder")
    form = QtWidgets.QFormLayout(dlg)

    lay_cb = QtWidgets.QComboBox(dlg)
    lay_cb.addItems(list(ki.KITCHEN_LAYOUTS))
    len_sb = QtWidgets.QDoubleSpinBox(dlg)
    len_sb.setRange(0.8, 12.0); len_sb.setDecimals(2); len_sb.setSuffix(" m"); len_sb.setValue(3.00)
    ret_sb = QtWidgets.QDoubleSpinBox(dlg)
    ret_sb.setRange(0.8, 10.0); ret_sb.setDecimals(2); ret_sb.setSuffix(" m"); ret_sb.setValue(2.20)
    sty_cb = QtWidgets.QComboBox(dlg)
    sty_cb.addItems(list(ki.KITCHEN_STYLES))
    fin_cb = QtWidgets.QComboBox(dlg)
    fin_cb.addItems(list(ki.KITCHEN_FINISHES.keys()))
    wall_cb = QtWidgets.QCheckBox("Include overhead wall cabinets", dlg); wall_cb.setChecked(True)
    tall_cb = QtWidgets.QCheckBox("Include tall pantry unit", dlg); tall_cb.setChecked(True)
    back_cb = QtWidgets.QCheckBox("Include backsplash", dlg); back_cb.setChecked(True)

    form.addRow("Layout:", lay_cb)
    form.addRow("Main run length:", len_sb)
    form.addRow("Return wing length (L-shape):", ret_sb)
    form.addRow("Door style:", sty_cb)
    form.addRow("Finish palette:", fin_cb)
    form.addRow(wall_cb)
    form.addRow(tall_cb)
    form.addRow(back_cb)

    buttons = QtWidgets.QDialogButtonBox(
        QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel, dlg
    )
    buttons.accepted.connect(dlg.accept)
    buttons.rejected.connect(dlg.reject)
    form.addRow(buttons)
    if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
        return None
    return {
        "layout": lay_cb.currentText(),
        "length": len_sb.value(),
        "return_length": ret_sb.value(),
        "style": sty_cb.currentText(),
        "finish": fin_cb.currentText(),
        "include_wall_cabinets": wall_cb.isChecked(),
        "include_tall_unit": tall_cb.isChecked(),
        "include_backsplash": back_cb.isChecked(),
    }


def _prompt_kitchen_restyle_params(parent, current_meta: dict) -> tuple[str, str] | None:
    from PySide6 import QtWidgets

    dlg = QtWidgets.QDialog(parent)
    dlg.setWindowTitle("Kitchen & Interior — Click-to-Change Style / Finish")
    form = QtWidgets.QFormLayout(dlg)

    sty_cb = QtWidgets.QComboBox(dlg)
    sty_cb.addItems(list(ki.KITCHEN_STYLES))
    cur_sty = str(current_meta.get("style", "modern"))
    if cur_sty in ki.KITCHEN_STYLES:
        sty_cb.setCurrentText(cur_sty)

    fin_cb = QtWidgets.QComboBox(dlg)
    fin_cb.addItems(list(ki.KITCHEN_FINISHES.keys()))
    cur_fin = str(current_meta.get("finish", "warm_wood"))
    if cur_fin in ki.KITCHEN_FINISHES:
        fin_cb.setCurrentText(cur_fin)

    form.addRow("Door style:", sty_cb)
    form.addRow("Finish palette:", fin_cb)

    buttons = QtWidgets.QDialogButtonBox(
        QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel, dlg
    )
    buttons.accepted.connect(dlg.accept)
    buttons.rejected.connect(dlg.reject)
    form.addRow(buttons)
    if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
        return None
    return sty_cb.currentText(), fin_cb.currentText()


def _prompt_wardrobe_params(parent) -> tuple[float, float, float, int, str, bool] | None:
    from PySide6 import QtWidgets

    dlg = QtWidgets.QDialog(parent)
    dlg.setWindowTitle("Kitchen & Interior — Modular Wardrobe")
    form = QtWidgets.QFormLayout(dlg)

    w_sb = QtWidgets.QDoubleSpinBox(dlg)
    w_sb.setRange(0.4, 8.0); w_sb.setDecimals(2); w_sb.setSuffix(" m"); w_sb.setValue(2.00)
    h_sb = QtWidgets.QDoubleSpinBox(dlg)
    h_sb.setRange(1.0, 4.0); h_sb.setDecimals(2); h_sb.setSuffix(" m"); h_sb.setValue(2.40)
    d_sb = QtWidgets.QDoubleSpinBox(dlg)
    d_sb.setRange(0.3, 1.2); d_sb.setDecimals(2); d_sb.setSuffix(" m"); d_sb.setValue(0.60)
    doors_sb = QtWidgets.QSpinBox(dlg)
    doors_sb.setRange(1, 12); doors_sb.setValue(3)
    sty_cb = QtWidgets.QComboBox(dlg)
    sty_cb.addItems(list(ki.WARDROBE_STYLES))
    loft_cb = QtWidgets.QCheckBox("Include top loft storage", dlg); loft_cb.setChecked(True)

    form.addRow("Width:", w_sb)
    form.addRow("Height:", h_sb)
    form.addRow("Depth:", d_sb)
    form.addRow("Doors:", doors_sb)
    form.addRow("Style:", sty_cb)
    form.addRow(loft_cb)

    buttons = QtWidgets.QDialogButtonBox(
        QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel, dlg
    )
    buttons.accepted.connect(dlg.accept)
    buttons.rejected.connect(dlg.reject)
    form.addRow(buttons)
    if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
        return None
    return w_sb.value(), h_sb.value(), d_sb.value(), doors_sb.value(), sty_cb.currentText(), loft_cb.isChecked()


def _prompt_ceiling_params(parent) -> tuple[float, float, float, float, float] | None:
    from PySide6 import QtWidgets

    dlg = QtWidgets.QDialog(parent)
    dlg.setWindowTitle("Kitchen & Interior — POP / Cove False Ceiling")
    form = QtWidgets.QFormLayout(dlg)

    w_sb = QtWidgets.QDoubleSpinBox(dlg)
    w_sb.setRange(0.6, 30.0); w_sb.setDecimals(2); w_sb.setSuffix(" m"); w_sb.setValue(5.00)
    d_sb = QtWidgets.QDoubleSpinBox(dlg)
    d_sb.setRange(0.6, 30.0); d_sb.setDecimals(2); d_sb.setSuffix(" m"); d_sb.setValue(4.00)
    dr_sb = QtWidgets.QDoubleSpinBox(dlg)
    dr_sb.setRange(0.05, 1.5); dr_sb.setDecimals(2); dr_sb.setSuffix(" m"); dr_sb.setValue(0.18)
    bd_sb = QtWidgets.QDoubleSpinBox(dlg)
    bd_sb.setRange(0.10, 3.0); bd_sb.setDecimals(2); bd_sb.setSuffix(" m"); bd_sb.setValue(0.45)
    cr_sb = QtWidgets.QDoubleSpinBox(dlg)
    cr_sb.setRange(0.0, 0.6); cr_sb.setDecimals(2); cr_sb.setSuffix(" m"); cr_sb.setValue(0.10)

    form.addRow("Room width:", w_sb)
    form.addRow("Room depth:", d_sb)
    form.addRow("Ceiling drop:", dr_sb)
    form.addRow("Perimeter border:", bd_sb)
    form.addRow("LED cove recess:", cr_sb)

    buttons = QtWidgets.QDialogButtonBox(
        QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel, dlg
    )
    buttons.accepted.connect(dlg.accept)
    buttons.rejected.connect(dlg.reject)
    form.addRow(buttons)
    if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
        return None
    return w_sb.value(), d_sb.value(), dr_sb.value(), bd_sb.value(), cr_sb.value()


# =========================================================================== new SketchUp Pro extension registrations


def _register_joint_push_pull(api) -> None:
    def _run_jpp(arg: str = "", *, interactive: bool = False):
        prj = api.project
        if prj is None:
            return
        bids, _mids = _get_selection(api)
        if not bids:
            api.notify("Joint Push Pull: select at least one building first.")
            return
        distance, scope, new_sides = 0.5, "walls", False
        tokens = _parse_tokens(arg)
        if tokens:
            try:
                distance = float(tokens[0])
                if len(tokens) >= 2:
                    scope = tokens[1].lower()
                if len(tokens) >= 3:
                    new_sides = tokens[2].lower() in ("1", "true", "yes", "on")
            except ValueError:
                api.notify("Usage: JPP <distance> [walls|roof|non_floor|all] [new_sides]")
                return
        elif interactive and api.window is not None:
            params = _prompt_jpp_params(api.window)
            if params is None:
                return
            distance, scope, new_sides = params
        try:
            updated = jpp.apply_joint_push_pull(prj, bids, distance, scope=scope, new_sides=new_sides)
        except (ValueError, FaceError) as exc:
            api.notify(str(exc))
            return
        if updated:
            _refresh_after_edit(api, select_bids=updated)
            api.notify(f"Joint Push Pull ({scope}, {distance:+.2f} m): updated {len(updated)} building(s) (Ctrl+Z to undo)")
        else:
            api.notify("Joint Push Pull: no unlocked buildings updated.")

    def _run_vpp(arg: str = "", *, interactive: bool = False):
        prj = api.project
        if prj is None:
            return
        bids, _mids = _get_selection(api)
        if not bids:
            api.notify("Vector Push-Pull: select at least one building first.")
            return
        vx, vy, vz, scope = 0.0, 0.0, 1.0, "roof"
        tokens = _parse_tokens(arg)
        if len(tokens) >= 3:
            try:
                vx, vy, vz = float(tokens[0]), float(tokens[1]), float(tokens[2])
                if len(tokens) >= 4:
                    scope = tokens[3].lower()
            except ValueError:
                api.notify("Usage: VPP <vx> <vy> <vz> [roof|walls|non_floor|all]")
                return
        elif interactive and api.window is not None:
            params = _prompt_vpp_params(api.window)
            if params is None:
                return
            vx, vy, vz, scope = params
        try:
            updated = jpp.apply_vector_push_pull(prj, bids, (vx, vy, vz), scope=scope)
        except (ValueError, FaceError) as exc:
            api.notify(str(exc))
            return
        if updated:
            _refresh_after_edit(api, select_bids=updated)
            api.notify(
                f"Vector Push-Pull ({vx:.2f}, {vy:.2f}, {vz:.2f}): updated {len(updated)} building(s) (Ctrl+Z to undo)"
            )
        else:
            api.notify("Vector Push-Pull: no unlocked buildings updated.")

    def _run_thicken(arg: str = "", *, interactive: bool = False):
        prj = api.project
        if prj is None:
            return
        bids, _mids = _get_selection(api)
        if not bids:
            api.notify("Shell / Thicken: select at least one building first.")
            return
        thickness, direction, open_bottom = 0.25, "inward", True
        tokens = _parse_tokens(arg)
        if tokens:
            try:
                thickness = float(tokens[0])
                if len(tokens) >= 2:
                    direction = tokens[1].lower()
                if len(tokens) >= 3:
                    open_bottom = tokens[2].lower() not in ("0", "false", "no", "off")
            except ValueError:
                api.notify("Usage: THICKEN <thickness> [inward|outward|both] [open_bottom]")
                return
        elif interactive and api.window is not None:
            params = _prompt_thicken_params(api.window)
            if params is None:
                return
            thickness, direction, open_bottom = params
        try:
            updated = jpp.apply_thicken_shell(
                prj,
                bids,
                thickness,
                direction=direction,
                open_bottom=open_bottom,
            )
        except (ValueError, FaceError) as exc:
            api.notify(str(exc))
            return
        if updated:
            _refresh_after_edit(api, select_bids=updated)
            api.notify(
                f"Shell / Thicken ({thickness:.2f} m {direction}): updated {len(updated)} building(s) (Ctrl+Z to undo)"
            )
        else:
            api.notify("Shell / Thicken: no unlocked buildings updated.")

    api.add_menu_item(
        "Joint / Normal Push-Pull…",
        lambda *_a: _run_jpp(interactive=True),
        submenu="Joint Push Pull",
        tooltip="Extrude multiple curved or non-coplanar faces simultaneously along averaged vertex normals.",
    )
    api.add_menu_item(
        "Vector Push-Pull…",
        lambda *_a: _run_vpp(interactive=True),
        submenu="Joint Push Pull",
        tooltip="Extrude selected faces together along a specified 3D vector (vx, vy, vz).",
    )
    api.add_menu_item(
        "Shell / Thicken Solid…",
        lambda *_a: _run_thicken(interactive=True),
        submenu="Joint Push Pull",
        tooltip="Give uniform wall/roof thickness to an outer shell or curved surface.",
    )
    api.add_command(
        "JPP",
        lambda arg="": _run_jpp(arg, interactive=False),
        help_text="Joint Push Pull along averaged vertex normals: JPP [distance scope new_sides]",
    )
    api.add_command(
        "VPP",
        lambda arg="": _run_vpp(arg, interactive=False),
        help_text="Vector Push Pull along 3D vector: VPP <vx> <vy> <vz> [scope]",
    )
    api.add_command(
        "THICKEN",
        lambda arg="": _run_thicken(arg, interactive=False),
        help_text="Shell / thicken solid walls & roof: THICKEN [thickness inward|outward|both open_bottom]",
    )


def _register_jhs_powerbar(api) -> None:
    def _run_randomize(arg: str = "", *, interactive: bool = False):
        prj = api.project
        if prj is None:
            return
        bids, mids = _get_selection(api)
        if not bids and not mids:
            api.notify("JHS Randomize: select buildings or models first.")
            return
        s_min, s_max, y_min, y_max, seed = 0.85, 1.15, 0.0, 360.0, None
        tokens = _parse_tokens(arg)
        if tokens:
            try:
                if len(tokens) >= 2:
                    s_min, s_max = float(tokens[0]), float(tokens[1])
                if len(tokens) >= 4:
                    y_min, y_max = float(tokens[2]), float(tokens[3])
                if len(tokens) >= 5:
                    seed = int(tokens[4])
            except ValueError:
                api.notify("Usage: RANDXFORM [scale_min scale_max yaw_min yaw_max seed]")
                return
        elif interactive and api.window is not None:
            params = _prompt_randomize_params(api.window)
            if params is None:
                return
            s_min, s_max, y_min, y_max, seed = params
        try:
            res = randomize_selection_transform(
                prj,
                bids,
                mids,
                scale_min=s_min,
                scale_max=s_max,
                yaw_min=y_min,
                yaw_max=y_max,
                seed=seed,
            )
        except ValueError as exc:
            api.notify(str(exc))
            return
        if res["count"]:
            _refresh_after_edit(api, select_bids=bids, select_mids=mids)
            api.notify(f"JHS Randomize: transformed {res['count']} item(s) (Ctrl+Z to undo)")
        else:
            api.notify("JHS Randomize: no unlocked items selected.")

    def _run_mirror(arg: str = "", *, interactive: bool = False):
        prj = api.project
        if prj is None:
            return
        bids, mids = _get_selection(api)
        if not bids and not mids:
            api.notify("JHS Mirror: select buildings or models first.")
            return
        axis, copy_flag, origin = "x", True, 0.0
        tokens = _parse_tokens(arg)
        if tokens:
            try:
                axis = tokens[0].lower()
                if len(tokens) >= 2:
                    copy_flag = tokens[1].lower() not in ("0", "false", "no", "inplace")
                if len(tokens) >= 3:
                    origin = float(tokens[2])
            except ValueError:
                api.notify("Usage: MIRRORAXIS <x|y|z> [copy|inplace] [origin]")
                return
        elif interactive and api.window is not None:
            params = _prompt_mirror_params(api.window)
            if params is None:
                return
            axis, copy_flag, origin = params
        try:
            res_b, res_m = mirror_selection(prj, bids, mids, axis=axis, copy=copy_flag, origin=origin)
        except ValueError as exc:
            api.notify(str(exc))
            return
        _refresh_after_edit(api, select_bids=res_b, select_mids=res_m)
        mode = "copied" if copy_flag else "mirrored"
        api.notify(
            f"JHS Mirror ({axis.upper()}={origin:.2f}): {mode} {len(res_b)} building(s), {len(res_m)} model(s) "
            "(Ctrl+Z to undo)"
        )

    def _run_drop_surface(arg: str = ""):
        prj = api.project
        if prj is None:
            return
        bids, mids = _get_selection(api)
        if not bids and not mids:
            api.notify("JHS Drop to Terrain: select buildings or models first.")
            return
        moved = drop_to_surface(prj, bids, mids)
        if moved:
            _refresh_after_edit(api, select_bids=bids, select_mids=mids)
            api.notify(f"JHS Drop to Terrain: dropped {moved} item(s) onto surface (Ctrl+Z to undo)")
        else:
            api.notify("JHS Drop to Terrain: selected item(s) are already on the surface (or locked).")

    def _run_extrude_vec(arg: str = "", *, interactive: bool = False):
        prj = api.project
        if prj is None:
            return
        bids, _mids = _get_selection(api)
        if not bids:
            api.notify("JHS Extrude Along Vector: select a building whose footprint will be extruded.")
            return
        b = prj.building(bids[0])
        if b is None:
            return
        vx, vy, vz = 0.8, 0.0, 3.5
        tokens = _parse_tokens(arg)
        if len(tokens) >= 3:
            try:
                vx, vy, vz = float(tokens[0]), float(tokens[1]), float(tokens[2])
            except ValueError:
                api.notify("Usage: EXTRUDEVEC <vx> <vy> <vz>")
                return
        elif interactive and api.window is not None:
            params = _prompt_extrude_vec_params(api.window)
            if params is None:
                return
            vx, vy, vz = params
        try:
            solid = extrude_along_vector(b.polygon, (vx, vy, vz), base_z=float(b.base_z))
        except (ValueError, FaceError) as exc:
            api.notify(str(exc))
            return
        from .project import _with_solid

        prj.checkpoint()
        nb = prj.add_building(b.polygon, abs(vz), base_z=float(b.base_z), checkpoint=False)
        skewed = _with_solid(nb, solid)
        prj.buildings = [skewed if item.id == nb.id else item for item in prj.buildings]
        prj._rebuild()
        _refresh_after_edit(api, select_bids=[skewed.id])
        api.notify(f"JHS Extrude Along Vector ({vx:.2f}, {vy:.2f}, {vz:.2f}): created skewed solid (Ctrl+Z to undo)")

    api.add_menu_item(
        "Randomize Scale & Rotation…",
        lambda *_a: _run_randomize(interactive=True),
        submenu="JHS Powerbar",
        tooltip="Randomly vary uniform scale and Z-rotation on selected trees, shrubs, models, or buildings.",
    )
    api.add_menu_item(
        "Mirror Selection About Plane…",
        lambda *_a: _run_mirror(interactive=True),
        submenu="JHS Powerbar",
        tooltip="Mirror selected buildings or models across the X, Y, or Z coordinate plane.",
    )
    api.add_menu_item(
        "Drop to Terrain / Ground",
        lambda *_a: _run_drop_surface(),
        submenu="JHS Powerbar",
        tooltip="Drop selected items straight onto DEM terrain surface (if present) or ground Z=0.",
    )
    api.add_menu_item(
        "Extrude Footprint Along Vector…",
        lambda *_a: _run_extrude_vec(interactive=True),
        submenu="JHS Powerbar",
        tooltip="Extrude a building footprint along a 3D vector to create angled columns or skewed canopies.",
    )
    api.add_command(
        "RANDXFORM",
        lambda arg="": _run_randomize(arg, interactive=False),
        help_text="Randomize scale & yaw on selection: RANDXFORM [scale_min scale_max yaw_min yaw_max seed]",
    )
    api.add_command(
        "MIRRORAXIS",
        lambda arg="": _run_mirror(arg, interactive=False),
        help_text="Mirror selection across X/Y/Z plane: MIRRORAXIS <x|y|z> [copy|inplace] [origin]",
    )
    api.add_command(
        "DROPSURF",
        lambda arg="": _run_drop_surface(arg),
        help_text="Drop selected buildings and models onto DEM terrain surface or ground Z=0",
    )
    api.add_command(
        "EXTRUDEVEC",
        lambda arg="": _run_extrude_vec(arg, interactive=False),
        help_text="Extrude selected footprint along 3D vector: EXTRUDEVEC <vx> <vy> <vz>",
    )


def _register_kitchen_interior(api) -> None:
    def _run_kitchen(arg: str = "", *, interactive: bool = False):
        prj = api.project
        if prj is None:
            return
        params = {
            "layout": "straight",
            "length": 3.0,
            "return_length": 2.2,
            "style": "modern",
            "finish": "warm_wood",
            "include_wall_cabinets": True,
            "include_tall_unit": True,
            "include_backsplash": True,
        }
        tokens = _parse_tokens(arg)
        if tokens:
            try:
                if len(tokens) >= 1:
                    params["layout"] = tokens[0].lower()
                if len(tokens) >= 2:
                    params["length"] = float(tokens[1])
                if len(tokens) >= 3:
                    params["style"] = tokens[2].lower()
                if len(tokens) >= 4:
                    params["finish"] = tokens[3].lower()
                if len(tokens) >= 5:
                    params["return_length"] = float(tokens[4])
            except ValueError:
                api.notify("Usage: KITCHEN [straight|l_shape|island] [length] [modern|shaker|handleless] [finish]")
                return
        elif interactive and api.window is not None:
            picked = _prompt_kitchen_params(api.window)
            if picked is None:
                return
            params = picked
        try:
            m = ki.add_kitchen_model(prj, **params)
        except ValueError as exc:
            api.notify(str(exc))
            return
        _refresh_after_edit(api, select_bids=[], select_mids=[m.id])
        api.notify(
            f"Modular Kitchen ({params['layout']} · {params['style']} · {params['finish']}): added (Ctrl+Z to undo)"
        )

    def _run_restyle(arg: str = "", *, interactive: bool = False):
        prj = api.project
        if prj is None:
            return
        _bids, mids = _get_selection(api)
        target = None
        for mid in mids:
            m = prj.model(mid)
            if m is not None and ki.parse_kitchen_metadata(m) is not None:
                target = m
                break
        if target is None:
            api.notify("Click-to-Change Kitchen: select a parametric modular kitchen model first.")
            return
        cur_meta = ki.parse_kitchen_metadata(target) or {}
        style = cur_meta.get("style", "modern")
        finish = cur_meta.get("finish", "warm_wood")
        tokens = _parse_tokens(arg)
        if tokens:
            if len(tokens) >= 1 and tokens[0].lower() in ki.KITCHEN_STYLES:
                style = tokens[0].lower()
            elif len(tokens) >= 1 and tokens[0].lower() in ki.KITCHEN_FINISHES:
                finish = tokens[0].lower()
            else:
                api.notify("Usage: KITCHENSTYLE <style> [finish]")
                return
            if len(tokens) >= 2:
                finish = tokens[1].lower()
        elif interactive and api.window is not None:
            picked = _prompt_kitchen_restyle_params(api.window, cur_meta)
            if picked is None:
                return
            style, finish = picked
        else:
            # Cycle to next style for 1-click command convenience
            idx = ki.KITCHEN_STYLES.index(style) if style in ki.KITCHEN_STYLES else 0
            style = ki.KITCHEN_STYLES[(idx + 1) % len(ki.KITCHEN_STYLES)]
        try:
            updated = ki.restyled_kitchen_model(prj, target.id, style=style, finish=finish)
        except ValueError as exc:
            api.notify(str(exc))
            return
        _refresh_after_edit(api, select_bids=[], select_mids=[updated.id])
        api.notify(f"Kitchen restyled in-place -> {style} / {finish} (Ctrl+Z to undo)")

    def _run_wardrobe(arg: str = "", *, interactive: bool = False):
        prj = api.project
        if prj is None:
            return
        width, height, depth, doors, style, loft = 2.0, 2.4, 0.60, 3, "modern", True
        tokens = _parse_tokens(arg)
        if tokens:
            try:
                if len(tokens) >= 1:
                    width = float(tokens[0])
                if len(tokens) >= 2:
                    height = float(tokens[1])
                if len(tokens) >= 3:
                    depth = float(tokens[2])
                if len(tokens) >= 4:
                    doors = int(tokens[3])
                if len(tokens) >= 5:
                    style = tokens[4].lower()
                if len(tokens) >= 6:
                    loft = tokens[5].lower() not in ("0", "false", "no", "off")
            except ValueError:
                api.notify("Usage: WARDROBE [width height depth doors modern|shaker loft]")
                return
        elif interactive and api.window is not None:
            picked = _prompt_wardrobe_params(api.window)
            if picked is None:
                return
            width, height, depth, doors, style, loft = picked
        try:
            parts = ki.build_wardrobe_mesh(
                width=width,
                height=height,
                depth=depth,
                doors=doors,
                style=style,
                loft=loft,
            )
        except ValueError as exc:
            api.notify(str(exc))
            return
        prj.checkpoint()
        m = prj._add_geo_model(f"Wardrobe ({doors}-Door {style.title()})", parts, f"builtin:wardrobe:{style}")
        _refresh_after_edit(api, select_bids=[], select_mids=[m.id])
        api.notify(f"Modular Wardrobe: added {doors}-door {style} wardrobe (Ctrl+Z to undo)")

    def _run_ceiling(arg: str = "", *, interactive: bool = False):
        prj = api.project
        if prj is None:
            return
        width, depth, drop, border, cove_recess = 5.0, 4.0, 0.18, 0.45, 0.10
        tokens = _parse_tokens(arg)
        if tokens:
            try:
                if len(tokens) >= 1:
                    width = float(tokens[0])
                if len(tokens) >= 2:
                    depth = float(tokens[1])
                if len(tokens) >= 3:
                    drop = float(tokens[2])
                if len(tokens) >= 4:
                    border = float(tokens[3])
                if len(tokens) >= 5:
                    cove_recess = float(tokens[4])
            except ValueError:
                api.notify("Usage: FALSECEILING [width depth drop border cove_recess]")
                return
        elif interactive and api.window is not None:
            picked = _prompt_ceiling_params(api.window)
            if picked is None:
                return
            width, depth, drop, border, cove_recess = picked
        try:
            parts = ki.build_false_ceiling_mesh(
                width=width,
                depth=depth,
                drop=drop,
                border=border,
                cove_recess=cove_recess,
            )
        except ValueError as exc:
            api.notify(str(exc))
            return
        prj.checkpoint()
        m = prj._add_geo_model(f"POP Cove Ceiling ({width:.1f}×{depth:.1f}m)", parts, "builtin:false-ceiling")
        _refresh_after_edit(api, select_bids=[], select_mids=[m.id])
        api.notify(f"POP / Cove False Ceiling: added {width:.1f}×{depth:.1f} m ceiling (Ctrl+Z to undo)")

    api.add_menu_item(
        "Build Modular Kitchen…",
        lambda *_a: _run_kitchen(interactive=True),
        submenu="Kitchen & Interior",
        tooltip="Generate a parametric straight, L-shape, or island modular kitchen assembly.",
    )
    api.add_menu_item(
        "Click-to-Change Kitchen Style / Finish…",
        lambda *_a: _run_restyle(interactive=True),
        submenu="Kitchen & Interior",
        tooltip="Swap door style (modern/shaker/handleless) and finish on the selected kitchen in-place.",
    )
    api.add_menu_item(
        "Build Modular Wardrobe…",
        lambda *_a: _run_wardrobe(interactive=True),
        submenu="Kitchen & Interior",
        tooltip="Generate a parametric multi-door modular wardrobe with optional top loft.",
    )
    api.add_menu_item(
        "Build POP / Cove False Ceiling…",
        lambda *_a: _run_ceiling(interactive=True),
        submenu="Kitchen & Interior",
        tooltip="Generate a dropped perimeter POP/gypsum false ceiling with recessed LED cove pocket.",
    )
    api.add_command(
        "KITCHEN",
        lambda arg="": _run_kitchen(arg, interactive=False),
        help_text="Build a parametric modular kitchen: KITCHEN [straight|l_shape|island] [length] [style] [finish]",
    )
    api.add_command(
        "KITCHENSTYLE",
        lambda arg="": _run_restyle(arg, interactive=False),
        help_text="Click-to-Change style/finish on selected kitchen in-place: KITCHENSTYLE [style] [finish]",
    )
    api.add_command(
        "WARDROBE",
        lambda arg="": _run_wardrobe(arg, interactive=False),
        help_text="Build a parametric modular wardrobe: WARDROBE [width height depth doors style loft]",
    )
    api.add_command(
        "FALSECEILING",
        lambda arg="": _run_ceiling(arg, interactive=False),
        help_text="Build a POP/cove false ceiling: FALSECEILING [width depth drop border cove_recess]",
    )


# =========================================================================== public entrypoint

def register_builtin_plugins(manager) -> list:
    """Register all 11 SketchUp-equivalent built-in extensions on *manager*."""
    specs = [
        (
            "solid-inspector",
            "Solid Inspector",
            BUILTIN_VERSION,
            BUILTIN_AUTHOR,
            "Inspect 3D buildings and models for open or non-manifold edges and auto-repair closed solids.",
            "Analysis",
            _register_solid_inspector,
        ),
        (
            "round-corner",
            "RoundCorner & Bevel",
            BUILTIN_VERSION,
            BUILTIN_AUTHOR,
            "Round or bevel vertical corners and roof edges on selected buildings.",
            "Modeling",
            _register_round_corner,
        ),
        (
            "pipe-and-path",
            "Pipe & Copy Along Path",
            BUILTIN_VERSION,
            BUILTIN_AUTHOR,
            "Sweep circular pipes along 3D paths and distribute copies of selected items along paths.",
            "Modeling",
            _register_pipe_and_path,
        ),
        (
            "curtain-lattice",
            "Curtain Wall & Lattice",
            BUILTIN_VERSION,
            BUILTIN_AUTHOR,
            "Generate parametric glazed curtain walls and architectural bar lattices on building faces.",
            "Architecture",
            _register_curtain_lattice,
        ),
        (
            "bits-1001",
            "1001bit Architectural Tools",
            BUILTIN_VERSION,
            BUILTIN_AUTHOR,
            "Architectural geometry pack: rectangular grid array, edge division guides, 3D wall louvres, window sunshades (chajja), perforated Jali screens, roof rafters & purlins, and drop-to-ground.",
            "Architecture",
            _register_bits_1001,
        ),
        (
            "cleanup3",
            "CleanUp³ — Model Cleanup",
            BUILTIN_VERSION,
            BUILTIN_AUTHOR,
            "Purge unused tags and components, simplify collinear footprint vertices, and remove tiny degenerate buildings.",
            "Utilities",
            _register_cleanup3,
        ),
        (
            "selection-toys",
            "Selection Toys",
            BUILTIN_VERSION,
            BUILTIN_AUTHOR,
            "Fast selection utilities: invert selection, select all buildings or models, and deselect locked items.",
            "Selection",
            _register_selection_toys,
        ),
        (
            "material-takeoff",
            "Material Area & Volume Calculator",
            BUILTIN_VERSION,
            BUILTIN_AUTHOR,
            "Compute wall, roof, and floor areas (m²) and volumes (m³) grouped by material with one-click CSV export.",
            "Analysis",
            _register_material_takeoff,
        ),
        (
            "joint-push-pull",
            "Joint Push Pull",
            BUILTIN_VERSION,
            BUILTIN_AUTHOR,
            "Extrude multiple curved or non-coplanar faces along averaged vertex normals, push-pull along 3D vectors, and thicken outer shells uniformly.",
            "Modeling",
            _register_joint_push_pull,
        ),
        (
            "jhs-powerbar",
            "JHS Powerbar",
            BUILTIN_VERSION,
            BUILTIN_AUTHOR,
            "Essential architectural power tools: randomize scale & rotation, mirror across X/Y/Z planes, drop to DEM terrain/ground, and extrude footprints along 3D vectors.",
            "Modeling",
            _register_jhs_powerbar,
        ),
        (
            "kitchen-interior",
            "Kitchen & Interior Designer",
            BUILTIN_VERSION,
            BUILTIN_AUTHOR,
            "Click-to-Change parametric modular kitchens (straight, L-shape, island with 1-click style/finish swap), modular wardrobes, and POP/cove false ceilings.",
            "Architecture",
            _register_kitchen_interior,
        ),
    ]
    records = []
    for plugin_id, name, version, author, description, category, fn in specs:
        records.append(
            manager.register_builtin(
                plugin_id,
                name,
                version,
                author,
                description,
                category,
                fn,
            )
        )
    return records
