"""Turn a detected floor :class:`~postterra_sketchmapper.planpic.model.Plan` into 3D SketchMapper rooms.

Pure Python, no Qt: open rooms (no wall or opening all round) are left out and counted, every closed room becomes a
counter-clockwise rectilinear :class:`~postterra_sketchmapper.rooms.Room` with edges snapped to wall centre lines (or
pushed out half a wall), and every door or window that fits is placed in its room wall in the same single undo step.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry import Polygon, box

from .. import designs as ds
from .. import rectpoly as rp
from .. import room_ops
from .. import rooms as rm
from .model import DEFAULT_WALL_M, Opening, Plan, Room, door_swing_sign_px

MIN_THICKNESS_M = 0.08
MAX_THICKNESS_M = 0.50
DEFAULT_HEIGHT_M = 2.7
SLIDING_DOOR_MIN_M = 1.3
WINDOW_SILL_M = 0.9
CLEAR_GAP_M = 1.0  # clear gap (m) when shifting a new plan right of existing rooms
_SNAP_TOL_M = 0.05
_WALL_MATCH_MIN_M = 0.15


@dataclass
class AddResult:
    """Summary of what :func:`add_to_project` added to the project."""

    rooms: list[int]
    doors: int
    windows: int
    skipped: int
    open_left_out: int


def _median_thickness_m(plan: Plan) -> float:
    """One wall thickness (metres) for all imported rooms: median wall thickness, clamped to 0.08-0.50 m."""
    ts = [w.thickness * (plan.scale.sy if w.horizontal else plan.scale.sx) for w in plan.walls if w.thickness > 0]
    if ts:
        raw = float(np.median(ts))
    elif plan.thickness > 0:
        raw = float(plan.thickness) * math.sqrt(plan.scale.sx * plan.scale.sy)
    else:
        raw = DEFAULT_WALL_M
    return min(MAX_THICKNESS_M, max(MIN_THICKNESS_M, raw))


def _centre_lines_m(plan: Plan) -> list[tuple[bool, float, float, float, float]]:
    """Every wall and opening centre line in metres: ``(horizontal, v, lo, hi, half_thickness_m)``."""
    lines: list[tuple[bool, float, float, float, float]] = []
    for item in (*plan.walls, *plan.openings):
        a = plan.to_metres(item.x0, item.y0)
        b = plan.to_metres(item.x1, item.y1)
        if item.horizontal:
            half_t = item.thickness * plan.scale.sy / 2.0
            lines.append((True, a[1], min(a[0], b[0]), max(a[0], b[0]), half_t))
        else:
            half_t = item.thickness * plan.scale.sx / 2.0
            lines.append((False, a[0], min(a[1], b[1]), max(a[1], b[1]), half_t))
    return lines


def _snap_edge(edge: rp.Edge, lines: list[tuple[bool, float, float, float, float]], thickness: float) -> float:
    """Move an interior room edge outward onto the nearest matching wall centre line, else out by half *thickness*."""
    out_dir = -1.0 if edge.side() in ("south", "west") else 1.0
    best: tuple[tuple[float, float], float] | None = None
    for horiz, v, lo, hi, half_t in lines:
        if horiz != edge.horizontal:
            continue
        overlap = min(edge.hi, hi) - max(edge.lo, lo)
        if overlap <= 1e-4:
            continue
        delta = (v - edge.v) * out_dir
        if delta < -1e-4 or delta > max(half_t * 2.0, thickness) + _SNAP_TOL_M:
            continue
        err = abs(delta - half_t)
        if err > max(_SNAP_TOL_M, half_t * 0.5):
            continue
        score = (round(err, 3), -overlap)
        if best is None or score < best[0]:
            best = (score, v)
    if best is not None:
        return best[1]
    return edge.v + out_dir * (thickness / 2.0)


def _centreline_outline(plan: Plan, room: Room, lines: list[tuple[bool, float, float, float, float]],
                        thickness: float) -> list[tuple[float, float]] | None:
    """Counter-clockwise rectilinear wall centre-line outline (metres) for a closed plan room."""
    if room.polygon is None or room.polygon.is_empty:
        return None
    raw = [plan.to_metres(x, y) for x, y in list(room.polygon.exterior.coords)[:-1]]
    pts = rp.simplify(raw)
    if len(pts) < 4:
        return None
    if not rp.is_rectilinear(pts):
        pts = rp.rect_poly(rp.bbox(pts))

    edges = rp.edges(pts)
    snapped = [_snap_edge(e, lines, thickness) for e in edges]

    # Union the interior polygon with outward edge strips and convex corner squares so tiny thickness-step
    # jogs collapse cleanly without ever creating a self-intersecting outline.
    pieces = [Polygon(pts)]
    n = len(edges)
    for i, e in enumerate(edges):
        v_new = snapped[i]
        if e.horizontal:
            y0, y1 = min(e.v, v_new), max(e.v, v_new)
            if y1 - y0 > 1e-9:
                pieces.append(box(e.lo, y0, e.hi, y1))
        else:
            x0, x1 = min(e.v, v_new), max(e.v, v_new)
            if x1 - x0 > 1e-9:
                pieces.append(box(x0, e.lo, x1, e.hi))
    for i in range(n):
        e_prev = edges[(i - 1) % n]
        e_cur = edges[i]
        d1 = (e_prev.hi - e_prev.lo) * (1.0 if e_prev.fwd else -1.0)
        v1 = (d1, 0.0) if e_prev.horizontal else (0.0, d1)
        d2 = (e_cur.hi - e_cur.lo) * (1.0 if e_cur.fwd else -1.0)
        v2 = (d2, 0.0) if e_cur.horizontal else (0.0, d2)
        if v1[0] * v2[1] - v1[1] * v2[0] > 0.0:  # convex corner (CCW turn)
            cx, cy = pts[i]
            if e_prev.horizontal:
                ny, nx = snapped[(i - 1) % n], snapped[i]
            else:
                nx, ny = snapped[(i - 1) % n], snapped[i]
            if abs(nx - cx) > 1e-9 and abs(ny - cy) > 1e-9:
                pieces.append(box(min(cx, nx), min(cy, ny), max(cx, nx), max(cy, ny)))

    merged = shapely.union_all(pieces)
    if merged.is_empty:
        return None
    if not isinstance(merged, Polygon):
        polys = [g for g in getattr(merged, "geoms", []) if isinstance(g, Polygon) and g.area > 1e-9]
        if not polys:
            return None
        merged = max(polys, key=lambda g: g.area)

    centre = rp.simplify(list(merged.exterior.coords)[:-1])
    if len(centre) < 4 or not rp.is_rectilinear(centre):
        centre = rp.rect_poly(rp.bbox(centre)) if centre else []
    if len(centre) < 4 or rp.signed_area(centre) <= 0.0:
        return None
    return centre


def _room_outer_bbox(room: rm.Room) -> tuple[float, float, float, float]:
    """World (minx, miny, maxx, maxy) covering *room*'s outer wall band."""
    band = rm.wall_band(room)
    if not band.is_empty:
        return band.bounds
    x0, y0, x1, y1 = rp.bbox(room.world_outline())
    h = room.thickness / 2.0
    return (x0 - h, y0 - h, x1 + h, y1 + h)


def _clear_shift_x(existing_rooms: list[rm.Room], outlines: list[list[tuple[float, float]]], thickness: float) -> float:
    """Horizontal shift (metres) placing *outlines* clear to the right of *existing_rooms* if their boxes overlap."""
    if not existing_rooms or not outlines:
        return 0.0
    h = thickness / 2.0
    px0 = min(p[0] for o in outlines for p in o) - h
    py0 = min(p[1] for o in outlines for p in o) - h
    px1 = max(p[0] for o in outlines for p in o) + h
    py1 = max(p[1] for o in outlines for p in o) + h

    existing_boxes = [_room_outer_bbox(r) for r in existing_rooms]
    overlaps = any(
        px0 < bx1 + 1e-3 and bx0 < px1 + 1e-3 and py0 < by1 + 1e-3 and by0 < py1 + 1e-3
        for bx0, by0, bx1, by1 in existing_boxes
    )
    if not overlaps:
        return 0.0
    max_x = max(b[2] for b in existing_boxes)
    return max(0.0, max_x + CLEAR_GAP_M - px0)


def _opening_design(opening: Opening, width_m: float, thickness: float, wall_height: float):
    """``(design, values, z0, shape)`` for *opening*, or ``None`` if it cannot fit vertically in *wall_height*."""
    if opening.kind == "window":
        key = "window_sliding"
        z0 = WINDOW_SILL_M
    elif width_m <= SLIDING_DOOR_MIN_M:
        key = "door_panel"
        z0 = ds.THRESHOLD
    else:
        key = "door_sliding"
        z0 = ds.THRESHOLD

    d = ds.design(key)
    given: dict[str, float] = {"width": width_m, "depth": thickness}
    default_h = d.values(given)["height"]
    max_h = wall_height - ds.MARGIN - z0
    if default_h > max_h:
        given["height"] = max_h
    vals = d.values(given)
    shape = ds.opening_shape(key, vals)
    if z0 + float(shape[:, 1].max()) > wall_height - ds.MARGIN + 1e-9:
        return None
    return d, vals, z0, shape


def _door_axes(plan: Plan, opening: Opening, at: tuple[float, float], z0: float, half: float) -> np.ndarray:
    """Where the panel door of *opening* stands (*at*: the middle of its hole, on the wall's middle line), turned as the
    plan draws it. The design's handle is at its +x end and its leaf opens to +y: the hinge is at the plan's hinge end
    and the leaf opens to the side the plan's door swings to, so one of the two ways round is its mirror image."""
    sign = float(door_swing_sign_px(plan, opening))
    if opening.horizontal:  # (y runs down in the picture)
        to, free = np.array([0.0, -sign]), np.array([1.0, 0.0])
    else:
        to, free = np.array([sign, 0.0]), np.array([0.0, -1.0])
    if opening.hinge:  # hinge 0 is the end with the lower picture coordinate
        free = -free
    axes = np.eye(4)
    axes[:2, 0], axes[:2, 1] = free, to
    axes[:3, 3] = (at[0] - half * to[0], at[1] - half * to[1], z0)
    return axes


def _place_openings(prj, plan: Plan, added_rooms: list[rm.Room], thickness: float,
                    height: float, shift_x: float) -> tuple[int, int, int]:
    """Place each opening of *plan* into the matching wall of *added_rooms* with ``undo=False``."""
    doors = 0
    windows = 0
    skipped = 0
    half = thickness / 2.0
    perp_tol = max(thickness, _WALL_MATCH_MIN_M)
    nudge_tol = half + ds.MARGIN + _SNAP_TOL_M
    placed_spans: list[tuple[bool, float, float, float]] = []

    for o in plan.openings:
        a = plan.to_metres(o.x0, o.y0)
        b = plan.to_metres(o.x1, o.y1)
        mid = ((a[0] + b[0]) / 2.0 + shift_x, (a[1] + b[1]) / 2.0)
        w_m = math.dist(a, b)
        spec = _opening_design(o, w_m, thickness, height)
        if spec is None:
            skipped += 1
            continue
        d, vals, z0, shape = spec
        x_min, x_max = float(shape[:, 0].min()), float(shape[:, 0].max())

        best = None
        for room in added_rooms:
            for edge in range(len(room.outline)):
                seg = room.wall_segment(edge)
                sa, sb = seg
                seg_h = abs(sa[1] - sb[1]) < 1e-6
                if seg_h != o.horizontal:
                    continue
                perp = abs(mid[1] - sa[1]) if seg_h else abs(mid[0] - sa[0])
                if perp > perp_tol:
                    continue
                length = math.dist(sa, sb)
                if length < 1e-6:
                    continue
                u2 = ((sb[0] - sa[0]) / length, (sb[1] - sa[1]) / length)
                at = (mid[0] - sa[0]) * u2[0] + (mid[1] - sa[1]) * u2[1]
                lo_at = half + ds.MARGIN - x_min
                hi_at = length - half - ds.MARGIN - x_max
                if lo_at > hi_at + 1e-9:
                    continue
                clamped = min(max(at, lo_at), hi_at)
                nudge = abs(clamped - at)
                if nudge > nudge_tol:
                    continue

                v_line = sa[1] if seg_h else sa[0]
                cx = sa[0] + clamped * u2[0]
                cy = sa[1] + clamped * u2[1]
                coord = cx if seg_h else cy
                o_lo, o_hi = coord + x_min, coord + x_max
                if any(
                    ph == seg_h and abs(pv - v_line) < thickness and min(o_hi, phi) - max(o_lo, plo) > -ds.MARGIN
                    for ph, pv, plo, phi in placed_spans
                ):
                    continue
                score = (round(perp, 3), round(nudge, 3), -length)
                if best is None or score < best[0]:
                    best = (score, seg, clamped, u2, v_line, o_lo, o_hi)

        if best is None:
            skipped += 1
            continue

        _, seg, at, u2, v_line, o_lo, o_hi = best
        n2 = room_ops._seg_normal(seg)
        origin = np.array([
            seg[0][0] + at * u2[0] + half * n2[0],
            seg[0][1] + at * u2[1] + half * n2[1],
            z0,
        ])
        axes = np.eye(4)
        axes[:3, 0], axes[:3, 1], axes[:3, 2], axes[:3, 3] = (*u2, 0.0), (*-n2, 0.0), (0.0, 0.0, 1.0), origin
        if d.key == "door_panel":
            axes = _door_axes(plan, o, (seg[0][0] + at * u2[0], seg[0][1] + at * u2[1]), z0, half)
        ds._add_component(prj, d, vals, ds.build(d.key, vals), axes, undo=False)
        placed_spans.append((o.horizontal, v_line, o_lo, o_hi))
        if o.kind == "door":
            doors += 1
        else:
            windows += 1

    return doors, windows, skipped


def add_to_project(prj, plan: Plan, height: float = DEFAULT_HEIGHT_M) -> AddResult:
    """Add *plan*'s closed rooms and openings to *prj* as SketchMapper rooms and wall designs in one undo step.

    Open rooms (``closed`` False) are left out and counted in :attr:`AddResult.open_left_out`. Raises
    :class:`ValueError` when *plan* has no rooms or *height* is not positive.
    """
    height = float(height)
    if not math.isfinite(height) or height <= 0.0:
        raise ValueError("Wall height must be more than zero.")
    if not plan.rooms:
        raise ValueError("The floor plan has no rooms to add.")

    closed_rooms = [r for r in plan.rooms if r.closed]
    open_left_out = len(plan.rooms) - len(closed_rooms)
    if not closed_rooms:
        return AddResult(rooms=[], doors=0, windows=0, skipped=0, open_left_out=open_left_out)

    thickness = _median_thickness_m(plan)
    lines = _centre_lines_m(plan)

    prepared: list[tuple[str, list[tuple[float, float]]]] = []
    for r in closed_rooms:
        centre = _centreline_outline(plan, r, lines, thickness)
        if centre is not None:
            prepared.append((r.name, centre))
    if not prepared:
        return AddResult(rooms=[], doors=0, windows=0, skipped=0, open_left_out=open_left_out)

    shift_x = _clear_shift_x(prj.rooms, [c for _, c in prepared], thickness)
    rid = rm.next_id(prj.rooms)
    new_rooms: list[rm.Room] = []
    for name, centre in prepared:
        shifted = [(p[0] + shift_x, p[1]) for p in centre]
        x0, y0, _, _ = rp.bbox(shifted)
        local = [(p[0] - x0, p[1] - y0) for p in shifted]
        new_rooms.append(
            rm.Room(
                id=rid,
                name=name,
                outline=local,
                origin=(x0, y0),
                angle=0.0,
                thickness=thickness,
                height=height,
                base_z=0.0,
                layer=prj.current_layer,
            )
        )
        rid += 1

    prj.checkpoint()
    try:
        prj.rooms.extend(new_rooms)
        doors, windows, skipped = _place_openings(prj, plan, new_rooms, thickness, height, shift_x)
    except Exception:
        prj.undo()
        if prj._redo:
            prj._redo.pop()
        raise

    return AddResult(
        rooms=[r.id for r in new_rooms],
        doors=doors,
        windows=windows,
        skipped=skipped,
        open_left_out=open_left_out,
    )
