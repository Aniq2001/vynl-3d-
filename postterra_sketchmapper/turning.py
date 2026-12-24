"""Turning anything, as SketchUp's Rotate: models and groups of models tilt round the red (x) and green (y) axes as
well as the blue (z) one; a dimension turns on its own; a text label goes with the building or model it was put on;
the scan itself turns round its middle; guides and the section plane turn too (worked out here, kept in the window).

Buildings stay upright: their walls stand on the ground, so they turn round the blue axis only."""
from __future__ import annotations

import math

import numpy as np

from . import dimensions as dims
from . import door_holes

AXES = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
AXIS_WORDS = {"x": "red", "y": "green", "z": "blue"}
LABEL_REACH = 0.1  # metres: a label this near a building or a model was put on it and goes with it
_CHUNK = 2_000_000  # points turned at a time: a big scan never needs a second full copy of itself at once


def _angle(value) -> float:
    try:
        a = float(value)
    except (TypeError, ValueError):
        raise ValueError("The angle must be a number of degrees") from None
    if not math.isfinite(a):
        raise ValueError("The angle must be a number of degrees")
    return a


def _axis(axis) -> str:
    a = str(axis).lower().strip()
    a = {"red": "x", "green": "y", "blue": "z"}.get(a, a)
    if a not in AXES:
        raise ValueError("The axis is red (x), green (y) or blue (z)")
    return a


def rotation(angle_deg, axis, centre) -> np.ndarray:
    """4x4: turn *angle_deg* round *axis* ("x", "y", "z" or a direction) through *centre*; a plus angle turns
    counter-clockwise when looking from the axis' tip, as the blue axis turns red into green."""
    u = np.asarray(AXES[_axis(axis)] if isinstance(axis, str) else axis, float)
    u = u / np.linalg.norm(u)
    t = math.radians(_angle(angle_deg))
    k = np.array([[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]])
    r = np.eye(3) + math.sin(t) * k + (1.0 - math.cos(t)) * (k @ k)
    c = np.zeros(3)
    c[:len(np.ravel(centre)[:3])] = np.ravel(centre)[:3]
    a = np.eye(4)
    a[:3, :3] = r
    a[:3, 3] = c - r @ c
    return a


def drag_angle(axis, centre, start, now) -> float:
    """Degrees turned round *axis* ("x", "y", "z", or any 3D direction vector) through *centre* from *start* to *now*
    (both in the plane square to the axis), in (-180, 180]."""
    c, p, q = np.asarray(centre, float)[:3], np.asarray(start, float)[:3], np.asarray(now, float)[:3]
    if isinstance(axis, str):
        i, j = {"x": (1, 2), "y": (2, 0), "z": (0, 1)}[_axis(axis)]
        a = math.degrees(math.atan2(q[j] - c[j], q[i] - c[i]) - math.atan2(p[j] - c[j], p[i] - c[i]))
        return (a + 180.0) % 360.0 - 180.0
    u = np.asarray(axis, float).ravel()[:3]
    un = float(np.linalg.norm(u))
    if un < 1e-12:
        raise ValueError("Rotation axis cannot be zero")
    u = u / un
    vp = (p - c) - u * float(np.dot(p - c, u))
    vq = (q - c) - u * float(np.dot(q - c, u))
    if float(np.linalg.norm(vp)) < 1e-12 or float(np.linalg.norm(vq)) < 1e-12:
        return 0.0
    a = math.degrees(math.atan2(float(np.dot(u, np.cross(vp, vq))), float(np.dot(vp, vq))))
    return (a + 180.0) % 360.0 - 180.0


# ---------------------------------------------------------------------------------------------- buildings, models
def items_middle(prj, base) -> np.ndarray:
    """The middle of the box round the (unlocked) items of a pose."""
    bounds = prj._pose_bounds(base)
    if bounds is None:
        return np.zeros(3)
    lo, hi = bounds
    return (np.asarray(lo, float) + np.asarray(hi, float)) / 2


def turn_items(prj, bids, mids, angle_deg, axis="z", centre=None, checkpoint: bool = True, base=None):
    """Turn buildings and models (with their stickers, dimensions, labels and groups) *angle_deg* round *axis*
    through *centre* (x, y, z; default: the middle of their box). Round the red or green axis only models tilt:
    buildings stay upright."""
    angle, axis = _angle(angle_deg), _axis(axis)
    if axis == "z":
        prj.rotate_items(bids, mids, angle, origin=None if centre is None else tuple(np.ravel(centre)[:2]),
                         checkpoint=checkpoint, base=base)
        return
    b_ids, m_ids = prj._selection(bids, mids)
    if b_ids:
        raise ValueError(f"Buildings stay upright: only models tilt round the {AXIS_WORDS[axis]} axis "
                         "(Rotate turns buildings round the blue axis)")
    c = None if centre is None else np.ravel(np.asarray(centre, float))[:3]
    prj._transform_items(b_ids, m_ids, lambda pose: rotation(angle, axis, items_middle(prj, pose) if c is None else c),
                         checkpoint, base)


def _fold_building(b, a: np.ndarray):
    """Rotate a Building's 3D solid (and roof solid if any) under arbitrary 3D rotation *a*."""
    from dataclasses import replace

    from shapely.geometry import MultiPoint
    from shapely.geometry.polygon import orient

    from .project import _solid_of

    s1 = _solid_of(b).transformed(a)
    poly = s1.footprint()
    if poly.is_empty or poly.area < 1e-6:
        hull = MultiPoint([(float(x), float(y)) for x, y in s1.vertices[:, :2]]).convex_hull
        if hull.geom_type == "Polygon" and hull.area >= 1e-6:
            poly = orient(hull, 1.0)
        else:
            poly = b.polygon
    base_z, roof_z, top_z = s1.heights()
    new_roof = b.roof
    if new_roof is not None and new_roof.solid is not None:
        rs = new_roof.solid.transformed(a)
        new_roof = new_roof.with_solid(rs)
        top_z = max(top_z, float(rs.vertices[:, 2].max()))
    return replace(b, polygon=poly, base_z=base_z, roof_z=roof_z, top_z=top_z, solid=s1, roof=new_roof)


def fold_items(prj, bids, mids, angle_deg, axis_vec, pivot, checkpoint: bool = True, base=None):
    """Rotate/fold selected buildings and models by *angle_deg* around an arbitrary 3D *axis_vec* through *pivot*.

    Used by SketchUp's Rotate (Q) click-drag custom 3D fold axis workflow (roof folds, awnings, tilted wings).
    Supports both imported 3D models (via 4×4 matrix) and building/roof solids (via ``Solid.transformed``).
    """
    from .project import _transform_sticker_frame

    angle = _angle(angle_deg)
    u = np.asarray(axis_vec, float).ravel()[:3]
    un = float(np.linalg.norm(u))
    if not math.isfinite(un) or un < 1e-9:
        raise ValueError("Custom fold axis cannot be zero")
    u = u / un
    c = np.asarray(pivot, float).ravel()[:3]
    b_ids, m_ids = prj._selection(bids, mids)
    b_ids, m_ids = prj._unlocked(b_ids, m_ids)
    if not b_ids and not m_ids:
        return
    pose = base if base is not None else prj.item_pose(b_ids, m_ids)
    a = rotation(angle, u, c)
    if checkpoint:
        prj.checkpoint()

    # Pure vertical axis: reuse standard vertical-preserving transform directly
    if abs(float(u[2])) >= 1.0 - 1e-6:
        prj._apply_transform(pose, a)
        return

    lb, lm = prj.locked_items()
    moved_buildings = False
    for i, b in enumerate(prj.buildings):
        if b.id in pose.get("buildings", {}) and b.id not in lb:
            prj.buildings[i] = _fold_building(pose["buildings"][b.id], a)
            moved_buildings = True
    for m in prj.models:
        if m.id in pose.get("models", {}) and m.id not in lm:
            m.matrix = a @ pose["models"][m.id]
    for gid, matrix in pose.get("groups", {}).items():
        g = prj.group(gid)
        if g is not None and not prj._stays(g, lb, lm):
            g.matrix = a @ matrix
    moved = set()
    for i, (sc, sn) in pose.get("stickers", {}).items():
        if i >= len(prj.stickers):
            continue
        st = prj.stickers[i]
        if (st.building_id is not None and st.building_id in lb) or (st.model_id is not None and st.model_id in lm):
            continue
        st.center, st.normal = _transform_sticker_frame(a, sc, sn)
        moved.add(i)
    for i, d0 in pose.get("dimensions", {}).items():
        o = d0.get("owner")
        if i < len(prj.dimensions) and o and o[1] not in (lb if o[0] == "b" else lm):
            prj.dimensions[i] = dims.transformed(d0, a)
    if pose.get("labels"):
        move_labels(prj, pose, a, lb, lm)
    if door_holes.follow(prj, pose.get("holes"), rebuild=False) or moved_buildings:
        prj._rebuild()
    else:
        prj._refresh_stickers(only=moved)


# ---------------------------------------------------------------------------------------------- dimensions
def dimension_middle(d) -> np.ndarray:
    return (np.asarray(d["a"], float) + np.asarray(d["b"], float)) / 2


def turn_dimension(prj, index: int, angle_deg, axis="z", centre=None, checkpoint: bool = True, base=None):
    """Turn dimension *index* on its own round its middle (or *centre*); *base* is the dimension as the drag found
    it, so the steps of a drag don't add up."""
    if not 0 <= int(index) < len(prj.dimensions):
        raise ValueError("No such dimension")
    d0 = dims.copy_dimension(base if base is not None else prj.dimensions[int(index)])
    c = dimension_middle(d0) if centre is None else np.ravel(np.asarray(centre, float))[:3]
    a = rotation(_angle(angle_deg), _axis(axis), c)
    if checkpoint:
        prj.checkpoint()
    prj.dimensions[int(index)] = dims.transformed(d0, a)


# ---------------------------------------------------------------------------------------------- text labels
def label_owner(prj, point, reach: float = LABEL_REACH):
    """["b", id] / ["m", id] of the building or model a label at *point* was put on, else None."""
    from shapely.geometry import Point

    p = np.ravel(np.asarray(point, float))[:3]
    if len(p) < 3 or not np.all(np.isfinite(p)):
        return None
    at = Point(float(p[0]), float(p[1]))
    for b in prj.buildings:
        top = max(b.roof_z, b.top_z if b.top_z is not None else b.roof_z)
        if b.base_z - reach <= p[2] <= top + reach and b.polygon.distance(at) <= reach:
            return ["b", int(b.id)]
    for m in prj.models:
        lo, hi = m.bounds()
        if np.all(p >= np.asarray(lo, float) - reach) and np.all(p <= np.asarray(hi, float) + reach):
            return ["m", int(m.id)]
    return None


def owned_labels(prj, bids, mids) -> dict:
    """{index: point_or_dict} of the text labels / leader callouts on these buildings or models."""
    bids, mids = set(bids), set(mids)
    out = {}
    for i, a in enumerate(prj.annotations):
        o = a.get("owner")
        if o and ((o[0] == "b" and o[1] in bids) or (o[0] == "m" and o[1] in mids)):
            if a.get("anchor") is not None or a.get("leader_end") is not None:
                entry = {"point": np.asarray(a["point"], float)}
                if a.get("anchor") is not None:
                    entry["anchor"] = np.asarray(a["anchor"], float)
                if a.get("leader_end") is not None:
                    entry["leader_end"] = np.asarray(a["leader_end"], float)
                out[i] = entry
            else:
                out[i] = np.asarray(a["point"], float)
    return out


def move_labels(prj, base, a, locked_b, locked_m):
    """Put the labels of a pose where transform *a* takes their building or model (not those on locked layers)."""
    for i, p in base.get("labels", {}).items():
        if i >= len(prj.annotations):
            continue
        o = prj.annotations[i].get("owner")
        if o and o[1] in (locked_b if o[0] == "b" else locked_m):
            continue
        if isinstance(p, dict):
            prj.annotations[i]["point"] = [float(c) for c in a[:3, :3] @ p["point"] + a[:3, 3]]
            if "anchor" in p:
                prj.annotations[i]["anchor"] = [float(c) for c in a[:3, :3] @ p["anchor"] + a[:3, 3]]
            if "leader_end" in p:
                prj.annotations[i]["leader_end"] = [float(c) for c in a[:3, :3] @ p["leader_end"] + a[:3, 3]]
        else:
            prj.annotations[i]["point"] = [float(c) for c in a[:3, :3] @ p + a[:3, 3]]


# ---------------------------------------------------------------------------------------------- the scan
def _scan_turned(prj) -> np.ndarray:
    m = getattr(prj.data, "turned", None)
    return np.eye(4) if m is None else np.asarray(m, float)


def scan_middle(prj) -> np.ndarray:
    """The middle of the box round the loaded scan (points or mesh)."""
    pc, mesh = prj.points_data, prj.mesh_data
    if pc is not None and len(pc.points):
        x0, y0, x1, y1 = pc.xy_bounds()
        z = pc.points[:, 2]
        return np.array([(x0 + x1) / 2, (y0 + y1) / 2, (float(z.min()) + float(z.max())) / 2])
    if mesh is not None:
        vs = [p.vertices for p in mesh.parts if len(p.vertices)]
        if vs:
            lo = np.min([v.min(axis=0) for v in vs], axis=0)
            hi = np.max([v.max(axis=0) for v in vs], axis=0)
            return (lo + hi) / 2
    raise ValueError("Open a scan first: there is no scan to turn")


def _turn_points(pts: np.ndarray, a: np.ndarray) -> np.ndarray:
    r, t = a[:3, :3].T, a[:3, 3]
    out = np.empty_like(pts)  # a new array: what was worked out from the old one (bounds, the map) is redone
    for i in range(0, len(pts), _CHUNK):
        out[i:i + _CHUNK] = pts[i:i + _CHUNK] @ r + t
    return out


def _apply_to_scan(prj, a: np.ndarray):
    pc, mesh = prj.points_data, prj.mesh_data
    if pc is not None and len(pc.points):
        pc.points = _turn_points(np.asarray(pc.points, float), a)
    if mesh is not None:
        for part in mesh.parts:
            if len(part.vertices):
                part.vertices = _turn_points(np.asarray(part.vertices, float), a)
    prj._ground = None  # the ground under the scan is found again where it now is
    prj.data.turned = a @ _scan_turned(prj)


def put_scan_turn(prj, matrix):
    """Turn the scan to where *matrix* (4x4 from the file as loaded; None: as loaded) has it: undo, redo and
    opening a design. The points are never kept in the undo steps, only this matrix."""
    if prj.data is None:
        return
    want = np.eye(4) if matrix is None else np.asarray(matrix, float).reshape(4, 4)
    have = _scan_turned(prj)
    if np.allclose(want, have, atol=1e-12):
        return
    _apply_to_scan(prj, want @ np.linalg.inv(have))
    prj.data.turned = None if np.allclose(want, np.eye(4), atol=1e-12) else want


def scan_turn_state(prj):
    """What the undo steps and the saved design keep of a turned scan (None: as loaded)."""
    m = getattr(prj.data, "turned", None)
    return None if m is None else np.array(m, float)


def turn_scan(prj, angle_deg, axis="z", centre=None, checkpoint: bool = True):
    """Turn the loaded scan *angle_deg* round *axis* through *centre* (default: its middle). One undo step."""
    if prj.data is None or (prj.points_data is None and prj.mesh_data is None):
        raise ValueError("Open a scan first: there is no scan to turn")
    angle, axis = _angle(angle_deg), _axis(axis)
    c = scan_middle(prj) if centre is None else np.ravel(np.asarray(centre, float))[:3]
    if checkpoint:
        prj.checkpoint()
    _apply_to_scan(prj, rotation(angle, axis, c))


# ---------------------------------------------------------------------------------------------- guides, section
def turn_guide(guide: dict, angle_deg, centre) -> dict:
    """A guide line {"p", "u", "z"} turned round the blue axis through *centre* (x, y)."""
    a = rotation(_angle(angle_deg), "z", (*np.ravel(centre)[:2], 0.0))
    p = a[:2, :2] @ np.asarray(guide["p"], float)[:2] + a[:2, 3]
    u = a[:2, :2] @ np.asarray(guide["u"], float)[:2]
    return dict(guide, p=p, u=u / max(float(np.linalg.norm(u)), 1e-12))


def turn_section(section: dict, angle_deg, axis="z") -> dict:
    """The section plane {"origin", "normal"} turned round *axis* through its own origin."""
    a = rotation(_angle(angle_deg), _axis(axis), section["origin"])
    n = a[:3, :3] @ np.asarray(section["normal"], float)
    return dict(section, normal=n / max(float(np.linalg.norm(n)), 1e-12))
