"""SketchUp-style Smart Inference Engine (pure geometry, no Qt).

Provides live geometric inference for drawing and moving on the ground plane:

* **Point snaps**: Endpoint (green), Midpoint (cyan), Intersection (red), Center (blue), On Edge (red).
* **Directional inferences** from an anchor ``base``: Red / Green drawing axes (respecting turned axes),
  **Parallel to edge** (magenta), **Perpendicular to edge** (magenta), and **From edge / Extension** (magenta).
* **Hover-to-teach ("From Point") alignment guides**: remembers up to 3 hovered corners/midpoints and up to 3
  hovered edges so moving into alignment with a remembered point draws dotted alignment guides (and snaps to the
  intersection when two guides cross).
* **Shift inference lock**: locks onto the active axis, parallel, perpendicular, extension, or from-point line while
  still projecting hovered endpoints/midpoints onto that locked line.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import rectdraw as rd

INFER_TOL_DEG = 3.0  # angular snap band for axes, parallel, and perpendicular inferences
MAX_TAUGHT_POINTS = 3
MAX_TAUGHT_EDGES = 3

INFER_COLORS: dict[str, str] = {
    "end": "#22c55e",
    "mid": "#06b6d4",
    "cen": "#3b82f6",
    "int": "#ef4444",
    "near": "#ef4444",
    "on_edge": "#ef4444",
    "perp": "#d946ef",
    "perpendicular": "#d946ef",
    "parallel": "#d946ef",
    "extension": "#d946ef",
    "axis_x": "#ef4444",
    "axis_y": "#22c55e",
    "from_x": "#ef4444",
    "from_y": "#22c55e",
    "from_edge": "#d946ef",
    "from_both": "#f59e0b",
}

INFER_LABELS: dict[str, str] = {
    "end": "Endpoint",
    "mid": "Midpoint",
    "cen": "Center",
    "int": "Intersection",
    "near": "On Edge",
    "on_edge": "On Edge",
    "perp": "Perpendicular",
    "perpendicular": "Perpendicular to edge",
    "parallel": "Parallel to edge",
    "extension": "From edge",
    "axis_x": "On Red Axis",
    "axis_y": "On Green Axis",
    "from_x": "From Point",
    "from_y": "From Point",
    "from_edge": "From Point (aligned)",
    "from_both": "Aligned to 2 Points",
}


@dataclass(frozen=True)
class InferenceGuide:
    """One visual guide line to render in the 3D viewport."""

    kind: str
    start: tuple[float, float]
    end: tuple[float, float]
    color: str
    dashed: bool = True
    ref_edge: tuple[float, float, float, float] | None = None


@dataclass(frozen=True)
class InferenceLock:
    """A Shift-locked inference line ``origin + t * direction``."""

    origin: tuple[float, float]
    direction: tuple[float, float]
    kind: str
    label: str
    color: str
    ref_edge: tuple[float, float, float, float] | None = None


@dataclass(frozen=True)
class InferenceResult:
    """Resolved snap point and its visual guides / lockable direction."""

    point: tuple[float, float]
    kind: str
    label: str
    color: str
    guides: tuple[InferenceGuide, ...] = ()
    line_origin: tuple[float, float] | None = None
    line_dir: tuple[float, float] | None = None
    ref_edge: tuple[float, float, float, float] | None = None
    locked: bool = False

    def as_lock(self) -> InferenceLock | None:
        if self.line_origin is None or self.line_dir is None:
            return None
        return InferenceLock(
            origin=self.line_origin,
            direction=self.line_dir,
            kind=self.kind,
            label=self.label,
            color=self.color,
            ref_edge=self.ref_edge,
        )


class InferenceMemory:
    """Recent hover-taught points and edges (SketchUp's 'hover for a moment to reference')."""

    def __init__(self, max_points: int = MAX_TAUGHT_POINTS, max_edges: int = MAX_TAUGHT_EDGES):
        self.max_points = max(1, int(max_points))
        self.max_edges = max(1, int(max_edges))
        self.points: list[tuple[float, float]] = []
        self.edges: list[tuple[float, float, float, float]] = []

    def clear(self) -> None:
        self.points.clear()
        self.edges.clear()

    def teach_point(self, pt) -> None:
        x, y = float(pt[0]), float(pt[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            return
        self.points = [p for p in self.points if math.hypot(p[0] - x, p[1] - y) > 1e-3]
        self.points.append((x, y))
        if len(self.points) > self.max_points:
            self.points = self.points[-self.max_points :]

    def teach_edge(self, seg) -> None:
        a = tuple(float(v) for v in seg[:4])
        if not all(math.isfinite(v) for v in a):
            return
        if math.hypot(a[2] - a[0], a[3] - a[1]) < 1e-6:
            return
        rev = (a[2], a[3], a[0], a[1])

        def _same(e1, e2):
            return (
                math.hypot(e1[0] - e2[0], e1[1] - e2[1]) < 1e-3
                and math.hypot(e1[2] - e2[2], e1[3] - e2[3]) < 1e-3
            )

        self.edges = [e for e in self.edges if not (_same(e, a) or _same(e, rev))]
        self.edges.append(a)
        if len(self.edges) > self.max_edges:
            self.edges = self.edges[-self.max_edges :]


def _as_segments(segments) -> np.ndarray:
    if segments is None:
        return np.empty((0, 4), float)
    arr = np.asarray(segments, float)
    if arr.size == 0:
        return np.empty((0, 4), float)
    arr = arr.reshape(-1, 4)
    finite = np.all(np.isfinite(arr), axis=1)
    return arr if np.all(finite) else arr[finite]


def _unit2(v) -> np.ndarray | None:
    a = np.asarray(v, float).ravel()[:2]
    n = float(math.hypot(a[0], a[1]))
    if n < 1e-9 or not math.isfinite(n):
        return None
    return a / n


def _project_point_on_line(pt, origin, direction) -> tuple[np.ndarray, float, float]:
    """Return ``(projected_xy, signed_t, perp_distance)`` of *pt* onto ``origin + t * direction``."""
    o = np.asarray(origin, float)[:2]
    d = np.asarray(direction, float)[:2]
    p = np.asarray(pt, float)[:2]
    rel = p - o
    t = float(rel[0] * d[0] + rel[1] * d[1])
    proj = o + t * d
    dist = float(math.hypot(p[0] - proj[0], p[1] - proj[1]))
    return proj, t, dist


def _line_intersection(o1, d1, o2, d2) -> np.ndarray | None:
    """Intersection of two 2D lines ``o1 + t*d1`` and ``o2 + s*d2``, or None if nearly parallel."""
    det = float(d1[0] * d2[1] - d1[1] * d2[0])
    if abs(det) < 1e-4:
        return None
    dx = float(o2[0] - o1[0])
    dy = float(o2[1] - o1[1])
    t = (dx * d2[1] - dy * d2[0]) / det
    return np.array([o1[0] + t * d1[0], o1[1] + t * d1[1]], float)


def _directional_inference_dir(guide: InferenceGuide) -> tuple[float, float] | None:
    u = _unit2((guide.end[0] - guide.start[0], guide.end[1] - guide.start[1]))
    return None if u is None else (float(u[0]), float(u[1]))


def _find_direct_point_snap(
    xy: np.ndarray,
    seg: np.ndarray,
    centers,
    tolerance: float,
    kinds: set[str] | None = None,
    exclude_point: np.ndarray | None = None,
) -> tuple[tuple[float, float], str, tuple[float, float, float, float] | None] | None:
    """Fast priority point snap: end > mid > int > cen (returns ``(point, kind, ref_edge)``)."""
    allow = kinds if kinds is not None else {"end", "mid", "int", "cen"}
    tol = float(tolerance)
    if tol <= 0:
        return None
    best = None  # (rank, dist, point, kind, ref_edge)

    if len(seg):
        seg = _as_segments(seg)
    if len(seg):
        a = seg[:, :2]
        b = seg[:, 2:]
        if "end" in allow:
            da = np.hypot(a[:, 0] - xy[0], a[:, 1] - xy[1])
            db = np.hypot(b[:, 0] - xy[0], b[:, 1] - xy[1])
            if exclude_point is not None:
                da = np.where(np.hypot(a[:, 0] - exclude_point[0], a[:, 1] - exclude_point[1]) < 1e-4, np.inf, da)
                db = np.where(np.hypot(b[:, 0] - exclude_point[0], b[:, 1] - exclude_point[1]) < 1e-4, np.inf, db)
            ia = int(np.argmin(da))
            ib = int(np.argmin(db))
            if da[ia] <= db[ib]:
                d, pt, idx = float(da[ia]), (float(a[ia, 0]), float(a[ia, 1])), ia
            else:
                d, pt, idx = float(db[ib]), (float(b[ib, 0]), float(b[ib, 1])), ib
            if d <= tol:
                best = (0, d, pt, "end", tuple(float(v) for v in seg[idx]))

        if "mid" in allow and best is None:
            mids = 0.5 * (a + b)
            dm = np.hypot(mids[:, 0] - xy[0], mids[:, 1] - xy[1])
            if exclude_point is not None:
                dm = np.where(
                    np.hypot(mids[:, 0] - exclude_point[0], mids[:, 1] - exclude_point[1]) < 1e-4,
                    np.inf,
                    dm,
                )
            im = int(np.argmin(dm))
            if float(dm[im]) <= tol:
                best = (1, float(dm[im]), (float(mids[im, 0]), float(mids[im, 1])), "mid", tuple(float(v) for v in seg[im]))

        if "int" in allow and best is None and len(seg) >= 2:
            # Restrict segment intersection test to segments whose bbox is near xy (fast!)
            pad = tol * 2.5
            near_mask = (
                (np.minimum(a[:, 0], b[:, 0]) <= xy[0] + pad)
                & (np.maximum(a[:, 0], b[:, 0]) >= xy[0] - pad)
                & (np.minimum(a[:, 1], b[:, 1]) <= xy[1] + pad)
                & (np.maximum(a[:, 1], b[:, 1]) >= xy[1] - pad)
            )
            near_idx = np.flatnonzero(near_mask)[:16]
            for ii in range(len(near_idx)):
                s1 = seg[near_idx[ii]]
                p1, q1 = s1[:2], s1[2:]
                r = q1 - p1
                for jj in range(ii + 1, len(near_idx)):
                    s2 = seg[near_idx[jj]]
                    p2, q2 = s2[:2], s2[2:]
                    sv = q2 - p2
                    denom = float(r[0] * sv[1] - r[1] * sv[0])
                    if abs(denom) < 1e-9:
                        continue
                    diff = p2 - p1
                    t = float(diff[0] * sv[1] - diff[1] * sv[0]) / denom
                    u = float(diff[0] * r[1] - diff[1] * r[0]) / denom
                    if -1e-6 <= t <= 1.0 + 1e-6 and -1e-6 <= u <= 1.0 + 1e-6:
                        ix = float(p1[0] + t * r[0])
                        iy = float(p1[1] + t * r[1])
                        if exclude_point is not None and math.hypot(ix - exclude_point[0], iy - exclude_point[1]) < 1e-4:
                            continue
                        d = math.hypot(ix - xy[0], iy - xy[1])
                        if d <= tol and (best is None or (2, d) < best[:2]):
                            best = (2, d, (ix, iy), "int", tuple(float(v) for v in s1))

    if "cen" in allow and best is None and centers is not None:
        c = np.asarray(centers, float).reshape(-1, 2)
        c = c[np.all(np.isfinite(c), axis=1)] if len(c) else c
        if len(c):
            dc = np.hypot(c[:, 0] - xy[0], c[:, 1] - xy[1])
            if exclude_point is not None:
                dc = np.where(np.hypot(c[:, 0] - exclude_point[0], c[:, 1] - exclude_point[1]) < 1e-4, np.inf, dc)
            ic = int(np.argmin(dc))
            if float(dc[ic]) <= tol:
                best = (3, float(dc[ic]), (float(c[ic, 0]), float(c[ic, 1])), "cen", None)

    return None if best is None else (best[2], best[3], best[4])


def _find_on_edge_snap(
    xy: np.ndarray,
    seg: np.ndarray,
    tolerance: float,
    base: np.ndarray | None = None,
    allow_perp: bool = True,
    exclude_point: np.ndarray | None = None,
) -> tuple[tuple[float, float], str, tuple[float, float, float, float]] | None:
    """Find perpendicular foot (if *base* given) or nearest point on any segment within *tolerance*."""
    seg = _as_segments(seg)
    if not len(seg) or not (math.isfinite(tolerance) and tolerance > 0):
        return None
    a = seg[:, :2]
    b = seg[:, 2:]
    ab = b - a
    l2 = np.einsum("ij,ij->i", ab, ab)
    valid = l2 > 1e-12
    if not np.any(valid):
        return None

    # Perpendicular foot from base onto segment
    if allow_perp and base is not None:
        t_perp = np.divide(np.einsum("ij,ij->i", base - a, ab), l2, out=np.full(len(seg), -1.0), where=valid)
        in_seg = valid & (t_perp >= 0.0) & (t_perp <= 1.0)
        if np.any(in_seg):
            feet = a[in_seg] + t_perp[in_seg, None] * ab[in_seg]
            df = np.hypot(feet[:, 0] - xy[0], feet[:, 1] - xy[1])
            # Exclude degenerate feet right on top of base itself
            dbase = np.hypot(feet[:, 0] - base[0], feet[:, 1] - base[1])
            ok = (df <= tolerance) & (dbase > 1e-4)
            if np.any(ok):
                idxs = np.flatnonzero(in_seg)[ok]
                best_k = int(np.argmin(df[ok]))
                idx = int(idxs[best_k])
                foot = a[idx] + t_perp[idx] * ab[idx]
                return (float(foot[0]), float(foot[1])), "perp", tuple(float(v) for v in seg[idx])

    # Nearest point on segment
    t = np.clip(np.divide(np.einsum("ij,ij->i", xy - a, ab), l2, out=np.zeros(len(seg)), where=valid), 0.0, 1.0)
    pts = a + t[:, None] * ab
    d = np.hypot(pts[:, 0] - xy[0], pts[:, 1] - xy[1])
    d = np.where(valid, d, np.inf)
    if exclude_point is not None:
        d = np.where(np.hypot(pts[:, 0] - exclude_point[0], pts[:, 1] - exclude_point[1]) < 1e-4, np.inf, d)
    i = int(np.argmin(d))
    if float(d[i]) <= tolerance:
        return (float(pts[i, 0]), float(pts[i, 1])), "on_edge", tuple(float(v) for v in seg[i])
    return None


def _candidate_edges(
    seg: np.ndarray,
    points: list[np.ndarray],
    memory: InferenceMemory | None,
    reach: float,
) -> list[tuple[float, float, float, float]]:
    """Prioritise hover-taught edges first, then nearby scene edges."""
    out: list[tuple[float, float, float, float]] = []
    if memory is not None and memory.edges:
        out.extend(reversed(memory.edges))
    if len(seg) and points:
        near = rd.nearby_edges(seg, points, reach=max(reach, 10.0), limit=12)
        for row in near:
            e = tuple(float(v) for v in row)
            if e not in out:
                out.append(e)
    return out


def _edge_extension_snap(
    xy: np.ndarray,
    edges: list[tuple[float, float, float, float]],
    tolerance: float,
    base: np.ndarray | None = None,
) -> InferenceResult | None:
    """Snap to the collinear extension of a hovered or nearby edge."""
    ext_tol = float(tolerance) * 0.70
    best = None  # (dist, proj, anchor_pt, u_dir, edge)
    for edge in edges:
        a = np.array(edge[:2], float)
        b = np.array(edge[2:], float)
        u = _unit2(b - a)
        if u is None:
            continue
        length = float(np.linalg.norm(b - a))
        proj, t, dist = _project_point_on_line(xy, a, u)
        # Only count outside the segment itself (inside is handled by on_edge)
        if dist <= ext_tol and (t < -1e-3 or t > length + 1e-3):
            # If base is present and NOT on this edge, avoid hijacking unrelated points far from the edge
            if abs(t) > max(length * 6.0, 60.0) and abs(t - length) > max(length * 6.0, 60.0):
                continue
            anchor = a if t < 0 else b
            if best is None or dist < best[0]:
                best = (dist, proj, anchor, u, edge)
    if best is None:
        return None
    _dist, proj, anchor, u, edge = best
    pt = (float(proj[0]), float(proj[1]))
    guide = InferenceGuide(
        kind="extension",
        start=(float(anchor[0]), float(anchor[1])),
        end=pt,
        color=INFER_COLORS["extension"],
        dashed=True,
        ref_edge=edge,
    )
    return InferenceResult(
        point=pt,
        kind="extension",
        label=INFER_LABELS["extension"],
        color=INFER_COLORS["extension"],
        guides=(guide,),
        line_origin=(float(anchor[0]), float(anchor[1])),
        line_dir=(float(u[0]), float(u[1])),
        ref_edge=edge,
    )


def _from_point_candidates(
    xy: np.ndarray,
    memory: InferenceMemory | None,
    axes_angle: float,
    tolerance: float,
    exclude_point: np.ndarray | None = None,
    extra_points=(),
    extra_edges=(),
) -> list[tuple[float, InferenceGuide, tuple[float, float], np.ndarray]]:
    """Return all active From-Point guides matching *xy* within *tolerance*.

    Each entry is ``(perp_dist, guide, origin_xy, unit_dir)``.
    """
    if tolerance <= 0:
        return []
    pts_to_check: list[tuple[float, float]] = []
    if memory is not None and memory.points:
        pts_to_check.extend(reversed(memory.points))
    for p in reversed(tuple(extra_points or ())):
        px, py = float(p[0]), float(p[1])
        if math.isfinite(px) and math.isfinite(py) and all(
            math.hypot(px - q[0], py - q[1]) > 1e-3 for q in pts_to_check
        ):
            pts_to_check.append((px, py))
    if not pts_to_check:
        return []

    red, green = rd.axis_dirs(axes_angle)
    dirs: list[tuple[str, np.ndarray, tuple[float, float, float, float] | None]] = [
        ("from_x", red, None),
        ("from_y", green, None),
    ]
    # Also include directions of taught / active edges (angled road or rotated building alignment!)
    edges_to_check: list[tuple[float, float, float, float]] = []
    if memory is not None and memory.edges:
        edges_to_check.extend(reversed(memory.edges))
    for e in reversed(tuple(extra_edges or ())):
        if len(e) >= 4:
            et = (float(e[0]), float(e[1]), float(e[2]), float(e[3]))
            if all(math.isfinite(v) for v in et):
                edges_to_check.append(et)
    seen_angs: list[float] = []
    for edge in edges_to_check:
        u = _unit2((edge[2] - edge[0], edge[3] - edge[1]))
        if u is None:
            continue
        ang = math.degrees(math.atan2(u[1], u[0]))
        if abs(rd.fold90(ang - axes_angle)) < 1.0:
            continue
        if any(abs(rd.fold90(ang - prev_a)) < 0.5 for prev_a in seen_angs):
            continue
        seen_angs.append(ang)
        dirs.append(("from_edge", u, edge))
        dirs.append(("from_edge", np.array([-u[1], u[0]]), edge))

    hits: list[tuple[float, InferenceGuide, tuple[float, float], np.ndarray]] = []
    for raw_pt in pts_to_check:
        pt = np.asarray(raw_pt, float)
        if exclude_point is not None and float(np.linalg.norm(pt - exclude_point)) < 1e-3:
            continue
        if float(np.linalg.norm(xy - pt)) < tolerance * 0.5:
            continue
        best_for_pt = None
        for kind, u, ref_edge in dirs:
            proj, _t, dist = _project_point_on_line(xy, pt, u)
            if dist <= tolerance and (best_for_pt is None or dist < best_for_pt[0]):
                guide = InferenceGuide(
                    kind=kind,
                    start=(float(pt[0]), float(pt[1])),
                    end=(float(proj[0]), float(proj[1])),
                    color=INFER_COLORS[kind],
                    dashed=True,
                    ref_edge=ref_edge,
                )
                best_for_pt = (dist, guide, (float(pt[0]), float(pt[1])), u)
        if best_for_pt is not None:
            hits.append(best_for_pt)
    hits.sort(key=lambda h: h[0])
    return hits


def _directional_inference(
    xy: np.ndarray,
    base: np.ndarray,
    edges: list[tuple[float, float, float, float]],
    axes_angle: float,
    tol_deg: float,
    allow_axis: bool,
    allow_parallel: bool,
    prev_dir: np.ndarray | None = None,
    near=None,
) -> InferenceResult | None:
    """Check Red/Green axis, Parallel to edge, and Perpendicular to edge from *base*. *near*(direction, metres from the
    line): is the mouse near enough on the screen (ui/cadtools._pull_near)? None: only the angle counts."""
    rel = xy - base
    length = float(math.hypot(rel[0], rel[1]))
    if length < 1e-5:
        return None
    ang = math.degrees(math.atan2(rel[1], rel[0]))
    best = None  # (off_deg, rank, kind, unit_dir, ref_edge)

    def pulls(off, u):
        return off <= tol_deg and (near is None or near(u, abs(float(u[0] * rel[1] - u[1] * rel[0]))))

    if allow_axis:
        red, green = rd.axis_dirs(axes_angle)
        for kind, vec in (("axis_x", red), ("axis_y", green)):
            for sign in (1.0, -1.0):
                u = vec * sign
                target = math.degrees(math.atan2(u[1], u[0]))
                off = abs(rd.norm_angle(ang - target))
                if pulls(off, u) and (best is None or (round(off, 6), 0) < (round(best[0], 6), best[1])):
                    best = (off, 0, kind, u, None)

    if allow_parallel:
        # Perpendicular / collinear to the previous drawn segment (super handy in Polygon!)
        if prev_dir is not None:
            u_prev = _unit2(prev_dir)
            if u_prev is not None:
                perp_prev = np.array([-u_prev[1], u_prev[0]])
                for sign in (1.0, -1.0):
                    u = perp_prev * sign
                    target = math.degrees(math.atan2(u[1], u[0]))
                    off = abs(rd.norm_angle(ang - target))
                    if pulls(off, u) and (best is None or (round(off, 6), 1) < (round(best[0], 6), best[1])):
                        best = (off, 1, "perpendicular", u, None)

        for rank_offset, edge in enumerate(edges):
            u_e = _unit2((edge[2] - edge[0], edge[3] - edge[1]))
            if u_e is None:
                continue
            edge_ang = math.degrees(math.atan2(u_e[1], u_e[0]))
            # Skip edges already square to the drawing axes (Red/Green handles those cleanly)
            if allow_axis and abs(rd.fold90(edge_ang - axes_angle)) < 0.75:
                continue
            perp_e = np.array([-u_e[1], u_e[0]])
            for kind, vec in (("parallel", u_e), ("perpendicular", perp_e)):
                for sign in (1.0, -1.0):
                    u = vec * sign
                    target = math.degrees(math.atan2(u[1], u[0]))
                    off = abs(rd.norm_angle(ang - target))
                    rank = 1 + (0 if rank_offset < MAX_TAUGHT_EDGES else 1)
                    if pulls(off, u) and (best is None or (round(off, 6), rank) < (round(best[0], 6), best[1])):
                        best = (off, rank, kind, u, edge)

    if best is None:
        return None
    _off, _rank, kind, u, ref_edge = best
    proj, _t, _d = _project_point_on_line(xy, base, u)
    pt = (float(proj[0]), float(proj[1]))
    guide = InferenceGuide(
        kind=kind,
        start=(float(base[0]), float(base[1])),
        end=pt,
        color=INFER_COLORS[kind],
        dashed=True,
        ref_edge=ref_edge,
    )
    return InferenceResult(
        point=pt,
        kind=kind,
        label=INFER_LABELS[kind],
        color=INFER_COLORS[kind],
        guides=(guide,),
        line_origin=(float(base[0]), float(base[1])),
        line_dir=(float(u[0]), float(u[1])),
        ref_edge=ref_edge,
    )


_KIND_ALIASES: dict[str, str] = {
    "end": "end",
    "endpoint": "end",
    "mid": "mid",
    "midpoint": "mid",
    "cen": "cen",
    "center": "cen",
    "int": "int",
    "intersection": "int",
    "perp": "perp",
    "perpendicular": "perp",
    "near": "near",
    "nearest": "near",
    "on_edge": "near",
}


def _normalize_kinds(kinds) -> set[str]:
    if kinds is None:
        return {"end", "mid", "cen", "int", "perp", "near"}
    out: set[str] = set()
    for k in kinds:
        mapped = _KIND_ALIASES.get(str(k).strip().lower())
        if mapped is not None:
            out.add(mapped)
    return out


def resolve_inference(
    raw_xy,
    segments=None,
    centers=(),
    *,
    tolerance: float = 0.5,
    base=None,
    axes_angle: float = 0.0,
    memory: InferenceMemory | None = None,
    kinds=None,
    allow_axis: bool = True,
    allow_parallel: bool = True,
    allow_from_point: bool = True,
    allow_perp: bool = True,
    tol_deg: float = INFER_TOL_DEG,
    prev_dir=None,
    lock: InferenceLock | None = None,
    extra_points=(),
    extra_edges=(),
    near=None,
) -> InferenceResult | None:
    """Resolve SketchUp-style smart inference for cursor position *raw_xy* on the ground plane. *near*: see
    _directional_inference."""
    xy = np.asarray(raw_xy, float).ravel()[:2]
    if not np.all(np.isfinite(xy)) or not (math.isfinite(tolerance) and tolerance >= 0.0):
        return None
    if not (math.isfinite(axes_angle) and math.isfinite(tol_deg)):
        axes_angle = 0.0
        tol_deg = INFER_TOL_DEG
    base_xy = None
    if base is not None:
        b = np.asarray(base, float).ravel()[:2]
        if len(b) == 2 and np.all(np.isfinite(b)):
            base_xy = b
    seg = _as_segments(segments)
    allow = _normalize_kinds(kinds)

    # 0. Active Shift Inference Lock: project cursor (or hovered point snap!) onto the locked line
    if lock is not None:
        u = _unit2(lock.direction)
        lo = np.asarray(lock.origin, float).ravel()[:2]
        if u is not None and len(lo) == 2 and np.all(np.isfinite(lo)):
            ref_pt = xy
            extra_guides: list[InferenceGuide] = []
            direct = _find_direct_point_snap(xy, seg, centers, tolerance, allow)
            if direct is not None:
                ref_pt = np.asarray(direct[0], float)
            proj, _t, _d = _project_point_on_line(ref_pt, lo, u)
            pt = (float(proj[0]), float(proj[1]))
            main_guide = InferenceGuide(
                kind=lock.kind,
                start=(float(lo[0]), float(lo[1])),
                end=pt,
                color=lock.color,
                dashed=False,
                ref_edge=lock.ref_edge,
            )
            extra_guides.append(main_guide)
            if direct is not None and math.hypot(ref_pt[0] - pt[0], ref_pt[1] - pt[1]) > 1e-3:
                extra_guides.append(
                    InferenceGuide(
                        kind="from_edge",
                        start=(float(ref_pt[0]), float(ref_pt[1])),
                        end=pt,
                        color=INFER_COLORS[direct[1]],
                        dashed=True,
                    )
                )
            return InferenceResult(
                point=pt,
                kind=lock.kind,
                label=f"Locked · {lock.label}",
                color=lock.color,
                guides=tuple(extra_guides),
                line_origin=(float(lo[0]), float(lo[1])),
                line_dir=(float(u[0]), float(u[1])),
                ref_edge=lock.ref_edge,
                locked=True,
            )

    # 1. Direct point snaps (Endpoint > Midpoint > Intersection > Center)
    direct = _find_direct_point_snap(xy, seg, centers, tolerance, allow, exclude_point=base_xy)
    if direct is not None:
        pt, kind, ref_edge = direct
        guides: list[InferenceGuide] = []
        if base_xy is not None:
            # Show matching axis guide if the snapped corner also aligns with base
            d_hit = _directional_inference(
                np.asarray(pt, float),
                base_xy,
                _candidate_edges(seg, [base_xy, np.asarray(pt, float)], memory, reach=tolerance * 40.0),
                axes_angle,
                tol_deg=1.0,
                allow_axis=allow_axis,
                allow_parallel=allow_parallel,
                prev_dir=prev_dir,
            )
            if d_hit is not None:
                guides.extend(d_hit.guides)
        return InferenceResult(
            point=pt,
            kind=kind,
            label=INFER_LABELS.get(kind, kind),
            color=INFER_COLORS.get(kind, "#22c55e"),
            guides=tuple(guides),
            line_origin=None if base_xy is None or not guides else (float(base_xy[0]), float(base_xy[1])),
            line_dir=None if not guides else _directional_inference_dir(guides[0]),
            ref_edge=ref_edge,
        )

    # 2. Perpendicular foot on a segment from base (when "perp" enabled)
    if allow_perp and base_xy is not None and "perp" in allow:
        perp_hit = _find_on_edge_snap(xy, seg, tolerance, base=base_xy, allow_perp=True)
        if perp_hit is not None and perp_hit[1] == "perp":
            pt, _k, ref_edge = perp_hit
            u = _unit2((pt[0] - base_xy[0], pt[1] - base_xy[1]))
            guide = InferenceGuide(
                kind="perp",
                start=(float(base_xy[0]), float(base_xy[1])),
                end=pt,
                color=INFER_COLORS["perp"],
                dashed=True,
                ref_edge=ref_edge,
            )
            return InferenceResult(
                point=pt,
                kind="perp",
                label=INFER_LABELS["perpendicular"],
                color=INFER_COLORS["perp"],
                guides=(guide,),
                line_origin=(float(base_xy[0]), float(base_xy[1])),
                line_dir=None if u is None else (float(u[0]), float(u[1])),
                ref_edge=ref_edge,
            )

    # Gather nearby / hover-taught edges once for directional + extension checks
    ref_pts = [xy] if base_xy is None else [base_xy, xy]
    edges = _candidate_edges(seg, ref_pts, memory, reach=max(tolerance * 50.0, 25.0)) if allow_parallel else []
    from_hits = (
        _from_point_candidates(
            xy,
            memory,
            axes_angle,
            tolerance,
            exclude_point=base_xy,
            extra_points=extra_points,
            extra_edges=extra_edges,
        )
        if allow_from_point
        else []
    )

    # 3. Directional inference from base (Axis / Parallel / Perpendicular) + optional From-Point intersection!
    if base_xy is not None and (allow_axis or allow_parallel):
        dir_res = _directional_inference(
            xy,
            base_xy,
            edges,
            axes_angle,
            tol_deg=tol_deg,
            allow_axis=allow_axis,
            allow_parallel=allow_parallel,
            prev_dir=prev_dir,
            near=near,
        )
        if dir_res is not None:
            # Check if a From-Point guide crosses this directional line right near the cursor!
            if from_hits and dir_res.line_dir is not None:
                u_main = np.asarray(dir_res.line_dir, float)
                for _d, f_guide, f_origin, f_dir in from_hits:
                    inter = _line_intersection(base_xy, u_main, np.asarray(f_origin, float), f_dir)
                    if (
                        inter is not None
                        and float(np.linalg.norm(inter - base_xy)) > 1e-4
                        and float(np.linalg.norm(inter - xy)) <= tolerance * 1.4
                    ):
                        ipt = (float(inter[0]), float(inter[1]))
                        g1 = InferenceGuide(
                            kind=dir_res.kind,
                            start=(float(base_xy[0]), float(base_xy[1])),
                            end=ipt,
                            color=dir_res.color,
                            dashed=True,
                            ref_edge=dir_res.ref_edge,
                        )
                        g2 = InferenceGuide(
                            kind=f_guide.kind,
                            start=f_guide.start,
                            end=ipt,
                            color=f_guide.color,
                            dashed=True,
                            ref_edge=f_guide.ref_edge,
                        )
                        return InferenceResult(
                            point=ipt,
                            kind=dir_res.kind,
                            label=f"{dir_res.label} · From Point",
                            color=dir_res.color,
                            guides=(g1, g2),
                            line_origin=dir_res.line_origin,
                            line_dir=dir_res.line_dir,
                            ref_edge=dir_res.ref_edge,
                        )
            return dir_res

    # 4. Dual From-Point intersection (2 remembered points crossing at right/aligned angle!)
    if len(from_hits) >= 2:
        for i in range(len(from_hits)):
            _d1, g1, o1, u1 = from_hits[i]
            for j in range(i + 1, len(from_hits)):
                _d2, g2, o2, u2 = from_hits[j]
                inter = _line_intersection(np.asarray(o1, float), u1, np.asarray(o2, float), u2)
                if (
                    inter is not None
                    and (base_xy is None or float(np.linalg.norm(inter - base_xy)) > 1e-4)
                    and float(np.linalg.norm(inter - xy)) <= tolerance * 1.5
                ):
                    ipt = (float(inter[0]), float(inter[1]))
                    ga = InferenceGuide(g1.kind, g1.start, ipt, g1.color, True, g1.ref_edge)
                    gb = InferenceGuide(g2.kind, g2.start, ipt, g2.color, True, g2.ref_edge)
                    return InferenceResult(
                        point=ipt,
                        kind="from_both",
                        label=INFER_LABELS["from_both"],
                        color=INFER_COLORS["from_both"],
                        guides=(ga, gb),
                    )

    # 5. Edge extension ("From edge", collinear extension of a hovered/nearby angled edge)
    if allow_parallel and edges:
        ext = _edge_extension_snap(xy, edges, tolerance, base=base_xy)
        if ext is not None:
            return ext

    # 6. Single From-Point alignment guide (e.g. starting a new rectangle flush with an existing building corner!)
    if from_hits:
        _d, g, o, u = from_hits[0]
        return InferenceResult(
            point=g.end,
            kind=g.kind,
            label=INFER_LABELS[g.kind],
            color=g.color,
            guides=(g,),
            line_origin=o,
            line_dir=(float(u[0]), float(u[1])),
            ref_edge=g.ref_edge,
        )

    # 7. On Edge snap (lowest priority so endpoints, midpoints, and guides win first)
    if "near" in allow:
        edge_hit = _find_on_edge_snap(xy, seg, tolerance, base=None, allow_perp=False, exclude_point=base_xy)
        if edge_hit is not None:
            pt, _k, ref_edge = edge_hit
            return InferenceResult(
                point=pt,
                kind="on_edge",
                label=INFER_LABELS["on_edge"],
                color=INFER_COLORS["on_edge"],
                ref_edge=ref_edge,
            )

    return None


from .line_align import (  # noqa: E402, F401
    ALIGN_BADGE_COLORS,
    ALIGN_COLORS,
    ALIGN_LABELS,
    OFF_AXIS_COLOR,
    LineAlignment,
    classify_line_alignment,
)

