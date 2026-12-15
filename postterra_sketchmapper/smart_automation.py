"""Zero-AI Smart Automation Engine for PostTerra SketchMapper.

100% offline, deterministic, undo-safe procedural automations that eliminate
repetitive modeling, framing, layout, cleanup, and presentation work — with
zero AI models and zero external services.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import shapely
from shapely.affinity import translate as _shp_translate
from shapely.geometry import Polygon


CATEGORIES: tuple[str, ...] = (
    "All",
    "Layout & Modeling",
    "Framing & Cost",
    "Showcase & Present",
    "Cleanup & Pipeline",
)


@dataclass(frozen=True)
class AutomationSpec:
    """Descriptor for one Smart Automation shown in the Automation Hub."""
    key: str
    title: str
    category: str
    summary: str
    icon: str
    params: dict[str, Any] = field(default_factory=dict)
    featured: bool = False


@dataclass
class AutomationResult:
    """Structured outcome returned by every Smart Automation run."""
    key: str
    title: str
    changed: bool
    summary: str
    details: list[str] = field(default_factory=list)
    open_dialog: str = ""  # optional UI follow-up: "bom", "stages", "present_golden", ""
    needs_render: bool = True


AUTOMATIONS: tuple[AutomationSpec, ...] = (
    AutomationSpec(
        key="client_ready_pipeline",
        title="Run Full Client-Ready Pipeline",
        category="Cleanup & Pipeline",
        summary="Chains Audit, Square Outlines, Ground Snap, Build Stages, Property Cards, and 4 Camera Scenes in one click.",
        icon="sparkles",
        featured=True,
    ),
    AutomationSpec(
        key="auto_floorplan",
        title="Auto Floor Plan Generator",
        category="Layout & Modeling",
        summary="Generates a complete labeled 2D + 3D floor plan (rooms, shared walls, doors & windows) from presets or fits a selected building.",
        icon="layout-columns",
        params={
            "preset": "3-Bed Bungalow",
            "width_m": 12.0,
            "depth_m": 10.0,
            "floors": 1,
            "add_openings": True,
        },
    ),
    AutomationSpec(
        key="snap_ground",
        title="Snap All to Ground",
        category="Layout & Modeling",
        summary="Drops floating or sunk buildings and 3D models cleanly onto exact site ground elevation.",
        icon="arrow-autofit-height",
    ),
    AutomationSpec(
        key="align_space",
        title="Auto-Align & Evenly Space",
        category="Layout & Modeling",
        summary="Aligns selected (or all) buildings and models cleanly in a row with an exact uniform gap.",
        icon="layout-columns",
        params={"gap_m": 2.0, "axis": "auto"},
    ),
    AutomationSpec(
        key="linear_array",
        title="Quick Linear Array Copy",
        category="Layout & Modeling",
        summary="Duplicates the selected (or last) building/model into N evenly spaced copies along X, Y, or Z.",
        icon="su-solid-tools",
        params={"count": 4, "spacing_m": 3.0, "axis": "X"},
    ),
    AutomationSpec(
        key="auto_roof",
        title="Auto-Roof All Flat Buildings",
        category="Layout & Modeling",
        summary="Applies a clean Gable, Hip, or Shed roof with overhang to every flat-roofed building.",
        icon="building-warehouse",
        params={"roof_kind": "gable", "pitch_deg": 25.0, "overhang_m": 0.45},
    ),
    AutomationSpec(
        key="square_outlines",
        title="Square & Clean Outlines",
        category="Layout & Modeling",
        summary="Removes hand-drawn jitter and snaps near-90° building corners within 6° to exact right angles.",
        icon="tool",
        params={"angle_tol_deg": 6.0},
    ),
    AutomationSpec(
        key="level_heights",
        title="Standardize Building Heights",
        category="Layout & Modeling",
        summary="Snaps building heights to clean architectural module increments (e.g. 0.5 m steps).",
        icon="offset",
        params={"increment_m": 0.5},
    ),
    AutomationSpec(
        key="auto_stages",
        title="Auto-Assign Build Stages",
        category="Framing & Cost",
        summary="Classifies all buildings and steel/timber models into Phase 1, 2, and 3 construction stages.",
        icon="layout-sidebar",
    ),
    AutomationSpec(
        key="framing_bom",
        title="Auto Framing BOM & RM Cost",
        category="Framing & Cost",
        summary="Computes C-Purlin & Hollow Steel quantities and total RM estimate, then opens the BOM Calculator.",
        icon="circle-check",
    ),
    AutomationSpec(
        key="auto_showcase",
        title="Auto-Fill Property Showcase Cards",
        category="Showcase & Present",
        summary="Populates height, footprint, floors, and RM unit schedules for every building for Present mode.",
        icon="sparkles",
        params={"currency": "RM", "overwrite": False},
    ),
    AutomationSpec(
        key="auto_scenes",
        title="Auto-Create 4 Camera Scenes",
        category="Showcase & Present",
        summary="Generates Hero 3/4, Top Site Plan, Front Elevation, and Aerial Overview views framed to your design.",
        icon="camera",
    ),
    AutomationSpec(
        key="golden_showcase",
        title="One-Click Golden Hour Showcase",
        category="Showcase & Present",
        summary="Auto-fills missing showcase cards, enters Present (F5), sets Sunset 18:00 lighting, and starts the tour.",
        icon="sun",
    ),
    AutomationSpec(
        key="project_audit",
        title="Audit & Auto-Fix Project Health",
        category="Cleanup & Pipeline",
        summary="Cleans invalid polygons, names unnamed buildings sequentially, and verifies scene integrity.",
        icon="circle-check",
    ),
)

AUTOMATION_BY_KEY: dict[str, AutomationSpec] = {a.key: a for a in AUTOMATIONS}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _item_bounds_xy(prj, kind: str, item_id: int) -> tuple[float, float, float, float] | None:
    if kind == "b":
        b = prj.building(item_id)
        if b is None or b.polygon.is_empty:
            return None
        return tuple(float(v) for v in b.polygon.bounds)
    m = prj.model(item_id)
    if m is None:
        return None
    lo, hi = m.bounds()
    return float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])


def _scene_bounds(prj) -> tuple[np.ndarray, np.ndarray]:
    """Compute world (min_xyz, max_xyz) across buildings and models."""
    xs, ys, zs = [], [], []
    for b in getattr(prj, "buildings", ()):
        if b.polygon is not None and not b.polygon.is_empty:
            minx, miny, maxx, maxy = b.polygon.bounds
            xs.extend([minx, maxx])
            ys.extend([miny, maxy])
            zs.extend([float(b.base_z), float(b.roof_z)])
    for m in getattr(prj, "models", ()):
        try:
            lo, hi = m.bounds()
            xs.extend([float(lo[0]), float(hi[0])])
            ys.extend([float(lo[1]), float(hi[1])])
            zs.extend([float(lo[2]), float(hi[2])])
        except Exception:
            pass
    if not xs:
        return np.array([-10.0, -10.0, 0.0]), np.array([10.0, 10.0, 6.0])
    return np.array([min(xs), min(ys), min(zs)], float), np.array([max(xs), max(ys), max(zs)], float)


def _restore_holes(outer: Polygon, holes: list) -> Polygon:
    """Re-attach valid interior rings (such as courtyards) that still lie inside *outer*."""
    if not holes:
        return outer
    kept = []
    for ring in holes:
        try:
            hole = Polygon(ring)
        except Exception:
            continue
        if hole.is_valid and not hole.is_empty and outer.contains(hole):
            kept.append(ring)
    if not kept:
        return outer
    cand = Polygon(outer.exterior.coords, kept)
    return cand if cand.is_valid and not cand.is_empty else outer


def _repair_polygon(poly: Polygon | None) -> Polygon | None:
    """Repair a self-intersecting or invalid polygon, returning the largest valid Polygon or None."""
    if poly is None or poly.is_empty:
        return None
    if poly.is_valid:
        return poly
    try:
        fixed = shapely.make_valid(poly)
    except Exception:
        fixed = poly.buffer(0)
    if fixed is None or fixed.is_empty:
        return None
    if isinstance(fixed, Polygon):
        return fixed if fixed.is_valid and not fixed.is_empty else None
    geoms = getattr(fixed, "geoms", ())
    polys = [g for g in geoms if isinstance(g, Polygon) and g.is_valid and not g.is_empty]
    if not polys:
        return None
    return max(polys, key=lambda g: float(g.area))


def _square_polygon_ring(poly: Polygon, angle_tol_deg: float = 6.0) -> Polygon:
    """Clean collinear jitter and square near-90° corners on an exterior polygon ring while keeping holes."""
    if poly is None or poly.is_empty:
        return poly
    holes = [list(ring.coords) for ring in poly.interiors]
    cleaned = poly.simplify(0.03, preserve_topology=True)
    if not isinstance(cleaned, Polygon) or cleaned.is_empty:
        return poly
    coords = list(cleaned.exterior.coords)[:-1]
    if len(coords) < 3:
        return poly

    pts = [np.array(c[:2], dtype=float) for c in coords]
    n = len(pts)

    # For 4-corner near-rectangles, fit an exact rectangle aligned to the longest edge
    if n == 4:
        edges = [pts[(i + 1) % 4] - pts[i] for i in range(4)]
        lens = [float(np.linalg.norm(e)) for e in edges]
        if min(lens) > 1e-4:
            angles = []
            for i in range(4):
                u = edges[i] / lens[i]
                v = edges[(i + 1) % 4] / lens[(i + 1) % 4]
                cos_a = max(-1.0, min(1.0, float(np.dot(u, v))))
                deg = math.degrees(math.acos(cos_a))
                angles.append(abs(deg - 90.0))
            if max(angles) <= max(angle_tol_deg, 1.0):
                k = int(np.argmax(lens))
                e0 = edges[k] / lens[k]
                e1 = np.array([-e0[1], e0[0]])
                origin = np.mean(pts, axis=0)
                rel = np.array([p - origin for p in pts])
                u_vals = rel @ e0
                v_vals = rel @ e1
                u0, u1 = float(u_vals.min()), float(u_vals.max())
                v0, v1 = float(v_vals.min()), float(v_vals.max())
                rect_pts = [
                    origin + u0 * e0 + v0 * e1,
                    origin + u1 * e0 + v0 * e1,
                    origin + u1 * e0 + v1 * e1,
                    origin + u0 * e0 + v1 * e1,
                ]
                cand = Polygon([(float(p[0]), float(p[1])) for p in rect_pts])
                if cand.is_valid and cand.area > 1e-3:
                    return _restore_holes(cand, holes)

    # General polygon: snap edges within angle_tol_deg of 90°/180° relative to the dominant edge
    longest_i = max(range(n), key=lambda i: float(np.linalg.norm(pts[(i + 1) % n] - pts[i])))
    base_e = pts[(longest_i + 1) % n] - pts[longest_i]
    base_len = float(np.linalg.norm(base_e))
    if base_len <= 1e-6:
        return _restore_holes(cleaned, holes)
    theta0 = math.atan2(base_e[1], base_e[0])
    cos_t, sin_t = math.cos(-theta0), math.sin(-theta0)
    rot = np.array([[cos_t, -sin_t], [sin_t, cos_t]])
    inv = np.array([[cos_t, sin_t], [-sin_t, cos_t]])
    origin = pts[0]
    local = np.array([rot @ (p - origin) for p in pts])

    tol_rad = math.radians(max(0.5, float(angle_tol_deg)))
    for i in range(n):
        j = (i + 1) % n
        dv = local[j] - local[i]
        seg_len = float(np.linalg.norm(dv))
        if seg_len < 1e-5:
            continue
        ang = math.atan2(dv[1], dv[0])
        nearest = round(ang / (math.pi / 2.0)) * (math.pi / 2.0)
        if abs(ang - nearest) <= tol_rad:
            if abs(math.sin(nearest)) < 0.5:
                avg_y = 0.5 * (local[i, 1] + local[j, 1])
                local[i, 1] = avg_y
                local[j, 1] = avg_y
            else:
                avg_x = 0.5 * (local[i, 0] + local[j, 0])
                local[i, 0] = avg_x
                local[j, 0] = avg_x

    snapped = [origin + inv @ p for p in local]
    cand = Polygon([(float(p[0]), float(p[1])) for p in snapped]).buffer(0)
    if isinstance(cand, Polygon) and cand.is_valid and cand.area > 0.25 * poly.area:
        return _restore_holes(cand, holes)
    return _restore_holes(cleaned, holes)


# ---------------------------------------------------------------------------
# Individual Smart Automations
# ---------------------------------------------------------------------------
def run_snap_ground(prj, selected_bids=(), selected_mids=(), **_kw) -> AutomationResult:
    """Drop all (or selected) buildings and models cleanly onto exact site ground_z."""
    target_bids = set(selected_bids) if (selected_bids or selected_mids) else {b.id for b in prj.buildings}
    target_mids = set(selected_mids) if (selected_bids or selected_mids) else {m.id for m in prj.models}
    locked_b, locked_m = prj.locked_items() if hasattr(prj, "locked_items") else (set(), set())
    target_bids -= locked_b
    target_mids -= locked_m

    if not target_bids and not target_mids:
        return AutomationResult("snap_ground", "Snap All to Ground", False,
                                "No buildings or models in the project to snap.", needs_render=False)

    # Determine ground elevation reference (if point cloud exists use ground_z, else z=0.0)
    def _gz(xy):
        if getattr(prj, "is_point_cloud", False):
            return float(prj.ground_z(xy))
        if getattr(prj, "is_mesh", False):
            return float(prj.ground_z(xy))
        return 0.0

    moved_b = 0
    moved_m = 0
    checkpointed = False

    for bid in [b.id for b in prj.buildings if b.id in target_bids]:
        b = prj.building(bid)
        if b is None or b.polygon is None or b.polygon.is_empty:
            continue
        c = b.polygon.centroid
        gz = _gz((c.x, c.y))
        dz = gz - float(b.base_z)
        if abs(dz) > 1e-4:
            if not checkpointed:
                prj.checkpoint()
                checkpointed = True
            prj.move_items([bid], [], 0.0, 0.0, dz, checkpoint=False)
            moved_b += 1

    for mid in [m.id for m in prj.models if m.id in target_mids]:
        m = prj.model(mid)
        if m is None:
            continue
        try:
            lo, hi = m.bounds()
            cx, cy = 0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])
            gz = _gz((cx, cy))
            dz = gz - float(lo[2])
            if abs(dz) > 1e-4:
                if not checkpointed:
                    prj.checkpoint()
                    checkpointed = True
                prj.move_items([], [mid], 0.0, 0.0, dz, checkpoint=False)
                moved_m += 1
        except Exception:
            pass

    if checkpointed:
        return AutomationResult(
            "snap_ground", "Snap All to Ground", True,
            f"Snapped {moved_b} building(s) and {moved_m} model(s) cleanly to ground level.",
            details=[f"Buildings grounded: {moved_b}", f"3D models grounded: {moved_m}"],
        )
    return AutomationResult("snap_ground", "Snap All to Ground", False,
                            "All buildings and models are already resting on ground level.", needs_render=False)


def run_align_space(prj, selected_bids=(), selected_mids=(), gap_m: float = 2.0, axis: str = "auto",
                    **_kw) -> AutomationResult:
    """Align selected (or all) buildings/models along a clean row with uniform spacing."""
    gap = max(0.0, float(gap_m))
    locked_b, locked_m = prj.locked_items() if hasattr(prj, "locked_items") else (set(), set())
    if selected_bids or selected_mids:
        items = [("b", bid) for bid in selected_bids if bid not in locked_b] + [
            ("m", mid) for mid in selected_mids if mid not in locked_m
        ]
    else:
        items = [("b", b.id) for b in prj.buildings if b.id not in locked_b] + [
            ("m", m.id) for m in prj.models if m.id not in locked_m
        ]

    boxes = []
    for kind, iid in items:
        bb = _item_bounds_xy(prj, kind, iid)
        if bb is not None:
            boxes.append((kind, iid, bb))

    if len(boxes) < 2:
        return AutomationResult("align_space", "Auto-Align & Evenly Space", False,
                                "Need at least 2 buildings or models to align and space.", needs_render=False)

    # Detect dominant spread axis if auto
    centers = [(0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])) for _, _, bb in boxes]
    span_x = max(c[0] for c in centers) - min(c[0] for c in centers)
    span_y = max(c[1] for c in centers) - min(c[1] for c in centers)
    ax = str(axis).upper()
    if ax not in ("X", "Y"):
        ax = "X" if span_x >= span_y else "Y"

    # Sort along chosen axis
    if ax == "X":
        boxes.sort(key=lambda t: (t[2][0] + t[2][2]) * 0.5)
        align_y = min(t[2][1] for t in boxes)  # align front edge cleanly
        cursor = boxes[0][2][0]
    else:
        boxes.sort(key=lambda t: (t[2][1] + t[2][3]) * 0.5)
        align_x = min(t[2][0] for t in boxes)
        cursor = boxes[0][2][1]

    moves = []
    for kind, iid, (minx, miny, maxx, maxy) in boxes:
        w, d = maxx - minx, maxy - miny
        if ax == "X":
            dx = cursor - minx
            dy = align_y - miny
            cursor += w + gap
        else:
            dx = align_x - minx
            dy = cursor - miny
            cursor += d + gap
        if abs(dx) > 1e-4 or abs(dy) > 1e-4:
            moves.append((kind, iid, dx, dy))

    if not moves:
        return AutomationResult("align_space", "Auto-Align & Evenly Space", False,
                                f"Items are already aligned along {ax} with {gap:.1f} m spacing.", needs_render=False)

    prj.checkpoint()
    for kind, iid, dx, dy in moves:
        if kind == "b":
            prj.move_buildings([iid], dx, dy, checkpoint=False)
        else:
            m = prj.model(iid)
            if m is not None:
                mat = np.array(m.matrix, float)
                mat[0, 3] += dx
                mat[1, 3] += dy
                m.matrix = mat
                m._bounds_cache = None
    prj._rebuild()
    return AutomationResult(
        "align_space", "Auto-Align & Evenly Space", True,
        f"Aligned {len(boxes)} item(s) along the {ax}-axis with {gap:.2f} m uniform spacing.",
        details=[f"Moved {len(moves)} item(s)", f"Axis: {ax}", f"Gap: {gap:.2f} m"],
    )


def run_linear_array(prj, selected_bids=(), selected_mids=(), count: int = 4, spacing_m: float = 3.0,
                     axis: str = "X", **_kw) -> AutomationResult:
    """Duplicate selected (or most recent) building/model into N evenly spaced copies along X, Y, or Z."""
    cnt = max(2, min(50, int(count)))
    step = float(spacing_m)
    if abs(step) < 1e-4:
        step = 3.0
    ax = str(axis).upper()
    if ax not in ("X", "Y", "Z"):
        ax = "X"

    bids = list(selected_bids)
    mids = list(selected_mids)
    if not bids and not mids:
        if prj.models:
            mids = [prj.models[-1].id]
        elif prj.buildings:
            bids = [prj.buildings[-1].id]
        else:
            return AutomationResult("linear_array", "Quick Linear Array Copy", False,
                                    "Add or select a building or 3D model first.", needs_render=False)

    dx = step if ax == "X" else 0.0
    dy = step if ax == "Y" else 0.0
    dz = step if ax == "Z" else 0.0

    # Build all offset transforms and pass them to _copy_with so the entire array is one undo step
    mats = []
    for i in range(1, cnt):
        mat = np.eye(4)
        mat[0, 3], mat[1, 3], mat[2, 3] = dx * i, dy * i, dz * i
        mats.append(mat)

    created_b, created_m = 0, 0
    if hasattr(prj, "_copy_with"):
        nb, nm = prj._copy_with(bids, mids, mats)
        created_b, created_m = len(nb), len(nm)
    else:
        prj.checkpoint()
        for i in range(1, cnt):
            nb, nm = prj.copy_items(bids, mids, dx * i, dy * i, dz * i)
            created_b += len(nb)
            created_m += len(nm)
        prj._rebuild()
    return AutomationResult(
        "linear_array", "Quick Linear Array Copy", True,
        f"Created {cnt - 1} arrayed copy set(s) ({created_b} building(s), {created_m} model(s)) at {step:.2f} m along {ax}.",
        details=[f"Total items in array: {cnt}", f"Spacing: {step:.2f} m along {ax}"],
    )


def run_auto_roof(prj, selected_bids=(), selected_mids=(), roof_kind: str = "gable", pitch_deg: float = 25.0,
                  overhang_m: float = 0.45, **_kw) -> AutomationResult:
    """Apply a clean architectural roof to every flat-roofed building (or selected buildings)."""
    from . import roofs

    kind = str(roof_kind).lower()
    if kind not in ("gable", "hip", "shed", "pyramid"):
        kind = "gable"
    pitch = max(5.0, min(60.0, float(pitch_deg)))
    overhang = max(0.0, min(1.5, float(overhang_m)))

    locked_b = prj.locked_items()[0] if hasattr(prj, "locked_items") else set()
    candidates = [b for b in prj.buildings if b.id not in locked_b and (not selected_bids or b.id in selected_bids)]
    targets = [b for b in candidates if b.roof is None or getattr(b.roof.spec, "kind", "flat") == "flat"]

    if not targets:
        return AutomationResult("auto_roof", "Auto-Roof All Flat Buildings", False,
                                "No flat-roofed buildings found to roof.", needs_render=False)

    spec = roofs.RoofSpec(kind=kind, pitch=pitch, overhang=overhang, locked=True)
    prj.checkpoint()
    roofed = 0
    for b in targets:
        try:
            prj.set_roof(b.id, spec, checkpoint=False)
            roofed += 1
        except Exception:
            pass

    if roofed:
        return AutomationResult(
            "auto_roof", "Auto-Roof All Flat Buildings", True,
            f"Applied {kind.title()} roofs ({pitch:.0f}° pitch, {overhang:.2f} m overhang) to {roofed} building(s).",
            details=[f"Buildings roofed: {roofed}", f"Roof style: {kind.title()} @ {pitch:.0f}°"],
        )
    return AutomationResult("auto_roof", "Auto-Roof All Flat Buildings", False,
                            "Could not apply roofs to the target buildings.", needs_render=False)


def run_square_outlines(prj, selected_bids=(), selected_mids=(), angle_tol_deg: float = 6.0, **_kw) -> AutomationResult:
    """Clean jittery polygons and snap near-90° corners to exact right angles."""
    locked_b = prj.locked_items()[0] if hasattr(prj, "locked_items") else set()
    target_ids = set(selected_bids) if selected_bids else {b.id for b in prj.buildings}
    target_ids -= locked_b

    if not target_ids:
        return AutomationResult("square_outlines", "Square & Clean Outlines", False,
                                "No buildings in the project to square.", needs_render=False)

    changed_count = 0
    updated = []
    checkpointed = False
    for b in prj.buildings:
        if b.id in target_ids and b.solid is None and b.polygon is not None and not b.polygon.is_empty:
            sq = _square_polygon_ring(b.polygon, angle_tol_deg=angle_tol_deg)
            if sq is not None and not sq.is_empty and not sq.equals_exact(b.polygon, tolerance=1e-3):
                if not checkpointed:
                    prj.checkpoint()
                    checkpointed = True
                updated.append(replace(b, polygon=sq))
                changed_count += 1
                continue
        updated.append(b)

    if checkpointed:
        prj.buildings = updated
        prj._rebuild()
        return AutomationResult(
            "square_outlines", "Square & Clean Outlines", True,
            f"Squared and cleaned outlines on {changed_count} building(s) (tolerance ±{float(angle_tol_deg):.0f}°).",
            details=[f"Squared buildings: {changed_count}"],
        )
    return AutomationResult("square_outlines", "Square & Clean Outlines", False,
                            "All building outlines are already square and clean.", needs_render=False)


def run_level_heights(prj, selected_bids=(), selected_mids=(), increment_m: float = 0.5, **_kw) -> AutomationResult:
    """Snap building heights to clean architectural module increments."""
    inc = max(0.1, float(increment_m))
    locked_b = prj.locked_items()[0] if hasattr(prj, "locked_items") else set()
    target_ids = set(selected_bids) if selected_bids else {b.id for b in prj.buildings}
    target_ids -= locked_b

    if not target_ids:
        return AutomationResult("level_heights", "Standardize Building Heights", False,
                                "No buildings in the project to level.", needs_render=False)

    changed_count = 0
    checkpointed = False
    for b in list(prj.buildings):
        if b.id not in target_ids:
            continue
        cur_h = float(b.height)
        snapped_h = max(inc, round(cur_h / inc) * inc)
        if abs(snapped_h - cur_h) > 1e-3:
            if not checkpointed:
                prj.checkpoint()
                checkpointed = True
            prj.set_building_height(b.id, snapped_h, checkpoint=False)
            changed_count += 1

    if changed_count:
        return AutomationResult(
            "level_heights", "Standardize Building Heights", True,
            f"Standardized heights on {changed_count} building(s) to {inc:.2f} m increments.",
            details=[f"Adjusted buildings: {changed_count}", f"Module step: {inc:.2f} m"],
        )
    return AutomationResult("level_heights", "Standardize Building Heights", False,
                            f"All building heights already align to {inc:.2f} m increments.", needs_render=False)


def run_auto_stages(prj, **_kw) -> AutomationResult:
    """Auto-classify every building & model into Phase 1/2/3 construction stages."""
    from . import build_stages as bs

    counts = {1: 0, 2: 0, 3: 0}
    for b in getattr(prj, "buildings", ()):
        st = int(bs.infer_stage(b))
        bs.set_item_stage(prj, "building", b.id, st)
        counts[st] = counts.get(st, 0) + 1
    for m in getattr(prj, "models", ()):
        st = int(bs.infer_stage(m))
        bs.set_item_stage(prj, "model", m.id, st)
        counts[st] = counts.get(st, 0) + 1
    total = sum(counts.values())
    if total and hasattr(prj, "dirty"):
        prj.dirty = True
    return AutomationResult(
        "auto_stages", "Auto-Assign Build Stages", total > 0,
        f"Assigned {total} item(s) across 3 construction phases (P1: {counts[1]}, P2: {counts[2]}, P3: {counts[3]}).",
        details=[
            f"Phase 1 (Foundation & Framing): {counts[1]}",
            f"Phase 2 (Shell, Roof & Openings): {counts[2]}",
            f"Phase 3 (Finishes & Site): {counts[3]}",
        ],
        needs_render=False,
    )


def run_framing_bom(prj, **_kw) -> AutomationResult:
    """Compute structural framing takeoff & RM cost summary and request BOM dialog."""
    from . import framing_bom as fb

    report = fb.calculate_project_bom(prj) if hasattr(fb, "calculate_project_bom") else None
    if report is not None and report.lines:
        cur = report.currency or "RM"
        summary = f"Estimated {len(report.lines)} structural line item(s) · Total {cur} {float(report.grand_total):,.2f}."
    else:
        n_items = len(prj.buildings) + len(prj.models)
        summary = f"Ready to calculate framing BOM & RM cost for {n_items} scene item(s)."
    return AutomationResult(
        "framing_bom", "Auto Framing BOM & RM Cost", False,
        summary,
        open_dialog="bom",
        needs_render=False,
    )


def run_auto_showcase(prj, currency: str = "RM", overwrite: bool = False, **_kw) -> AutomationResult:
    """Auto-populate rich Property Showcase Cards (metrics + RM unit schedule) for buildings."""
    from . import showcase as sc

    cur = str(currency or "RM").upper()
    if cur not in sc.VALID_CURRENCIES:
        cur = "RM"
    if not prj.buildings:
        return AutomationResult("auto_showcase", "Auto-Fill Property Showcase Cards", False,
                                "Add at least one building first to generate showcase cards.", needs_render=False)

    created = 0
    skipped = 0
    # Deterministic per-sqft base rates by currency
    rate_sqft = {"RM": 560, "USD": 220, "SGD": 920, "AED": 850, "EUR": 260}.get(cur, 560)

    for idx, b in enumerate(prj.buildings, start=1):
        existing = sc.get_card(prj, b.id)
        if existing is not None and not overwrite:
            skipped += 1
            continue
        m = sc.building_metrics(prj, b.id)
        area_sqft = max(250.0, float(m.get("footprint_sqft", 600.0)))
        floors = max(1, int(m.get("est_floors", 1)))
        u1_sqft = int(round(max(350.0, min(950.0, area_sqft * 0.45)) / 10.0) * 10)
        u2_sqft = int(round(max(650.0, min(1600.0, area_sqft * 0.72)) / 10.0) * 10)
        p1 = int(round(u1_sqft * rate_sqft / 1000.0) * 1000)
        p2 = int(round(u2_sqft * rate_sqft / 1000.0) * 1000)
        units = [
            sc.UnitSpec("Type A · 1 BR", f"{u1_sqft:,} ft²", f"{cur} {p1:,}", "Available"),
            sc.UnitSpec("Type B · 2 BR", f"{u2_sqft:,} ft²", f"{cur} {p2:,}", "Available"),
        ]
        if floors >= 3:
            ph_sqft = int(round(max(1200.0, min(3200.0, area_sqft * 1.05)) / 10.0) * 10)
            p3 = int(round(ph_sqft * rate_sqft * 1.15 / 1000.0) * 1000)
            units.append(sc.UnitSpec("Penthouse", f"{ph_sqft:,} ft²", f"{cur} {p3:,}", "Reserved"))

        title = (b.name or "").strip() or f"Building {idx}"
        card = sc.BuildingCard(
            bid=b.id,
            title=title,
            subtitle=f"{floors}-Storey · {m['footprint_m2']:.0f} m² Footprint",
            year="2026",
            status="Available",
            currency=cur,
            description=f"Auto-generated property sheet ({m['height_m']:.1f} m height, ~{m['gross_floor_m2']:.0f} m² GFA).",
            units=units,
            media=existing.media if existing is not None else [],
        )
        sc.set_card(prj, b.id, card)
        created += 1

    if created and hasattr(prj, "dirty"):
        prj.dirty = True
    return AutomationResult(
        "auto_showcase", "Auto-Fill Property Showcase Cards", created > 0,
        f"Generated {created} showcase card(s) ({skipped} existing kept) in {cur}.",
        details=[f"Created/updated: {created}", f"Skipped existing: {skipped}", f"Currency: {cur}"],
        needs_render=False,
    )


def run_auto_scenes(prj, **_kw) -> AutomationResult:
    """Auto-create 4 balanced architectural camera scenes framed to the whole design."""
    lo, hi = _scene_bounds(prj)
    center = 0.5 * (lo + hi)
    span = np.maximum(hi - lo, np.array([12.0, 12.0, 6.0]))
    diag = float(np.linalg.norm(span))
    dist = max(22.0, diag * 1.35)
    cx, cy, cz = float(center[0]), float(center[1]), float(center[2])

    specs = [
        ("Hero 3/4 View", (cx + dist * 0.72, cy - dist * 0.76, cz + dist * 0.52), (cx, cy, cz), (0.0, 0.0, 1.0)),
        ("Top Site Plan", (cx, cy - 0.01, cz + dist * 1.45), (cx, cy, cz), (0.0, 1.0, 0.0)),
        ("Front Elevation", (cx, cy - dist * 1.15, cz + span[2] * 0.25), (cx, cy, cz), (0.0, 0.0, 1.0)),
        ("Aerial Overview", (cx - dist * 0.85, cy - dist * 0.85, cz + dist * 0.95), (cx, cy, cz), (0.0, 0.0, 1.0)),
    ]

    existing_names = {s.get("name") for s in prj.scenes}
    added = 0
    for name, pos, focal, up in specs:
        cam = {"position": list(pos), "focal_point": list(focal), "up": list(up), "view_angle": 30.0}
        if name in existing_names:
            for s in prj.scenes:
                if s.get("name") == name:
                    s["camera"] = cam
                    break
        else:
            prj.add_scene(cam, name=name)
            added += 1

    if hasattr(prj, "dirty"):
        prj.dirty = True
    return AutomationResult(
        "auto_scenes", "Auto-Create 4 Camera Scenes", True,
        f"Created/updated 4 architectural camera scenes ({added} newly added).",
        details=[s[0] for s in specs],
        needs_render=False,
    )


def run_golden_showcase(prj, **_kw) -> AutomationResult:
    """Ensure showcase cards exist and signal the window to launch Golden Hour Present mode."""
    sc_res = run_auto_showcase(prj, currency="RM", overwrite=False)
    return AutomationResult(
        "golden_showcase", "One-Click Golden Hour Showcase", sc_res.changed,
        "Launching Present mode at Sunset (18:00 · Golden Hour) with interactive property tour!",
        details=sc_res.details,
        open_dialog="present_golden",
        needs_render=False,
    )


def run_project_audit(prj, **_kw) -> AutomationResult:
    """Repair invalid polygons, drop degenerate ones, name unnamed buildings, and fix collapsed heights."""
    fixes: list[str] = []
    checkpointed = False

    # 1. Repair self-intersecting polygons and remove empty or zero-area outlines
    valid_buildings = []
    removed = 0
    repaired_polys = 0
    for b in prj.buildings:
        poly = b.polygon
        if poly is None or poly.is_empty:
            if not checkpointed:
                prj.checkpoint()
                checkpointed = True
            removed += 1
            continue
        if not poly.is_valid:
            fixed = _repair_polygon(poly)
            if not checkpointed:
                prj.checkpoint()
                checkpointed = True
            if fixed is None or float(fixed.area) < 1e-4:
                removed += 1
                continue
            b = replace(b, polygon=fixed, solid=None)
            repaired_polys += 1
        elif float(poly.area) < 1e-4:
            if not checkpointed:
                prj.checkpoint()
                checkpointed = True
            removed += 1
            continue
        valid_buildings.append(b)
    if repaired_polys:
        fixes.append(f"Repaired {repaired_polys} invalid/self-intersecting building polygon(s)")
    if removed:
        fixes.append(f"Removed {removed} degenerate/empty building outline(s)")

    # 2. Name unnamed buildings sequentially
    named = 0
    final_buildings = []
    for idx, b in enumerate(valid_buildings, start=1):
        if not (b.name or "").strip():
            if not checkpointed:
                prj.checkpoint()
                checkpointed = True
            final_buildings.append(replace(b, name=f"Building {idx}"))
            named += 1
        else:
            final_buildings.append(b)
    if named:
        fixes.append(f"Assigned clean names to {named} unnamed building(s)")

    # 3. Repair collapsed building heights cleanly (preserving solids/roofs via set_building_height)
    low_ids = [b.id for b in final_buildings if float(b.height) < 0.3]
    if low_ids and not checkpointed:
        prj.checkpoint()
        checkpointed = True

    if checkpointed:
        prj.buildings = final_buildings
        fixed_h = 0
        for bid in low_ids:
            if hasattr(prj, "set_building_height"):
                prj.set_building_height(bid, 3.0, checkpoint=False)
            else:
                prj.buildings = [
                    replace(b, roof_z=float(b.base_z) + 3.0) if b.id == bid else b
                    for b in prj.buildings
                ]
            fixed_h += 1
        if fixed_h:
            fixes.append(f"Repaired {fixed_h} collapsed building height(s) to 3.0 m")
        prj._rebuild()
        return AutomationResult(
            "project_audit", "Audit & Auto-Fix Project Health", True,
            f"Completed health audit with {len(fixes)} automatic fix(es).",
            details=fixes,
        )
    return AutomationResult(
        "project_audit", "Audit & Auto-Fix Project Health", False,
        f"Project is healthy ({len(prj.buildings)} building(s), {len(prj.models)} model(s), 0 issues found).",
        details=["No broken polygons", "All buildings named", "All heights valid"],
        needs_render=False,
    )


def run_auto_floorplan(
    prj,
    selected_bids=(),
    selected_mids=(),
    preset: str = "3-Bed Bungalow",
    width_m: float | None = None,
    depth_m: float | None = None,
    height_m: float = 3.0,
    floors: int = 1,
    add_openings: bool = True,
    **_kw,
) -> AutomationResult:
    """One-click procedural 2D + 3D Floor Plan Generator (rooms + real cut-through doors & windows)."""
    from . import auto_floorplan as afp

    target_bid = int(selected_bids[0]) if len(selected_bids) == 1 else None
    res = afp.generate_floor_plan(
        prj,
        preset=str(preset),
        width_m=width_m,
        depth_m=depth_m,
        height_m=height_m,
        floors=int(floors),
        add_openings=bool(add_openings),
        target_building_id=target_bid,
    )
    where = f"inside building #{target_bid}" if target_bid is not None else f"{res.width_m:g} × {res.depth_m:g} m"
    floor_txt = f" across {res.floors} floors" if res.floors > 1 else ""
    summary = (
        f"Generated {res.preset} ({where}{floor_txt}): "
        f"{len(res.room_ids)} rooms, {res.doors} doors, {res.windows} windows "
        f"({res.total_area_m2:.1f} m² inside)."
    )
    details = [
        f"Rooms: {', '.join(res.room_names[:8])}" + (" …" if len(res.room_names) > 8 else ""),
        f"Openings placed: {res.doors} door(s), {res.windows} window(s)",
        "Switched view to Plan + 3D (Ctrl+Z undoes the whole floor plan)",
    ]
    return AutomationResult(
        "auto_floorplan",
        "Auto Floor Plan Generator",
        True,
        summary,
        details=details,
        open_dialog="plan_3d",
        needs_render=True,
    )


def run_client_ready_pipeline(prj, selected_bids=(), selected_mids=(), **_kw) -> AutomationResult:
    """One-click macro pipeline: Audit → Square → Ground Snap → Build Stages → Showcase Cards → 4 Camera Scenes."""
    steps = [
        ("Audit & Fix", lambda: run_project_audit(prj)),
        ("Square Outlines", lambda: run_square_outlines(prj)),
        ("Snap to Ground", lambda: run_snap_ground(prj)),
        ("Build Stages", lambda: run_auto_stages(prj)),
        ("Showcase Cards", lambda: run_auto_showcase(prj)),
        ("Camera Scenes", lambda: run_auto_scenes(prj)),
    ]
    details: list[str] = []
    any_changed = False
    needs_render = False
    for label, fn in steps:
        res = fn()
        any_changed = any_changed or res.changed
        needs_render = needs_render or (res.changed and res.needs_render)
        details.append(f"✓ {label}: {res.summary}")
    return AutomationResult(
        "client_ready_pipeline",
        "Run Full Client-Ready Pipeline",
        any_changed,
        f"Client-ready pipeline finished all {len(steps)} steps cleanly.",
        details=details,
        needs_render=needs_render,
    )


_DISPATCH = {
    "client_ready_pipeline": run_client_ready_pipeline,
    "auto_floorplan": run_auto_floorplan,
    "snap_ground": run_snap_ground,
    "align_space": run_align_space,
    "linear_array": run_linear_array,
    "auto_roof": run_auto_roof,
    "square_outlines": run_square_outlines,
    "level_heights": run_level_heights,
    "auto_stages": run_auto_stages,
    "framing_bom": run_framing_bom,
    "auto_showcase": run_auto_showcase,
    "auto_scenes": run_auto_scenes,
    "golden_showcase": run_golden_showcase,
    "project_audit": run_project_audit,
}


def run_automation(
    key: str,
    prj: Any,
    selected_bids: tuple[int, ...] | list[int] = (),
    selected_mids: tuple[int, ...] | list[int] = (),
    **params: Any,
) -> AutomationResult:
    """Execute any registered Smart Automation by *key*."""
    fn = _DISPATCH.get(str(key))
    if fn is None:
        raise ValueError(f"Unknown smart automation: {key!r}")
    return fn(prj, selected_bids=tuple(selected_bids), selected_mids=tuple(selected_mids), **params)
