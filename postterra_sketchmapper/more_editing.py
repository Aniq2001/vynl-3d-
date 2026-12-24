"""More editing, the part without a window (ui/more_editing.py has the tools and menus).

* Footprints: an ellipse, a smooth closed curve through points, ONE corner rounded or cut off.
* Edges: points that divide an edge into equal parts.
* Selecting: everything that touches a selection (spreading), and everything with the same shape and size.
* Components: swap copies for another component, put a copy's scale back, make its scale the component's own.
* Cut: what a copy on the clipboard leaves out (dimensions, roofs that follow the map photo, surface finishes), so a
  paste brings back all that was cut.

Every change is one undo step and puts new objects in the project (never changes one in place).
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import shapely
from shapely.geometry import Point, Polygon
from shapely.geometry.polygon import orient

from . import designs, door_holes

TOUCH = 0.02  # m: things this near each other touch
SAME = 0.02  # m: shapes that agree this well are the same
CORNER_TURN = 20.0  # degrees: a footprint that turns less is going round a curve, not a corner
MAX_PARTS = 1000
CURVE_STEPS = 8  # pieces between two points of a smooth curve
MIN_AREA = 0.01


# =========================================================================== footprints
def ellipse_ring(centre, first: float, second: float, turn_deg: float = 0.0, sides: int = 48) -> np.ndarray:
    """(n, 2) points round an ellipse: *first* is its radius along the direction *turn_deg*, *second* square to it."""
    a, b = float(first), float(second)
    if not (math.isfinite(a) and math.isfinite(b)) or a <= 0 or b <= 0:
        raise ValueError("Both radii of an ellipse must be more than 0.")
    n = max(8, int(sides))
    t = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
    c, s = math.cos(math.radians(turn_deg)), math.sin(math.radians(turn_deg))
    x, y = a * np.cos(t), b * np.sin(t)
    return np.column_stack([centre[0] + c * x - s * y, centre[1] + s * x + c * y])


def smooth_ring(points, steps: int = CURVE_STEPS) -> np.ndarray:
    """(n, 2) points of a smooth closed curve that passes through *points* (a centripetal Catmull-Rom spline: no
    loops or overshoot between points that are close together)."""
    p = []
    for q in np.asarray(points, float).reshape(-1, np.shape(points)[-1])[:, :2]:
        if not p or np.linalg.norm(q - p[-1]) > 1e-6:
            p.append(q)
    if len(p) > 1 and np.linalg.norm(p[0] - p[-1]) <= 1e-6:
        p.pop()
    if len(p) < 3:
        raise ValueError("A smooth curve needs at least 3 different points.")
    n, steps = len(p), max(1, int(steps))
    out = []
    for i in range(n):
        p0, p1, p2, p3 = p[i - 1], p[i], p[(i + 1) % n], p[(i + 2) % n]
        t1 = math.sqrt(np.linalg.norm(p1 - p0))
        t2 = t1 + math.sqrt(np.linalg.norm(p2 - p1))
        t3 = t2 + math.sqrt(np.linalg.norm(p3 - p2))
        for k in range(steps):
            t = t1 + (t2 - t1) * k / steps
            a1 = (t1 - t) / t1 * p0 + t / t1 * p1
            a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
            a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
            b1 = (t2 - t) / t2 * a1 + t / t2 * a2
            b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
            out.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    return np.array(out)


def footprint_of(ring, what: str = "shape") -> Polygon:
    """The ring as a footprint, or a ValueError that says what is wrong with it."""
    poly = Polygon(np.asarray(ring, float)[:, :2])
    if not poly.is_valid:
        raise ValueError(f"That {what} crosses itself: move the points so its line never goes over itself.")
    if poly.area < MIN_AREA:
        raise ValueError(f"That {what} is too small.")
    return orient(poly, 1.0)


# =========================================================================== one corner
def _ring_points(poly, ring: int) -> np.ndarray:
    r = poly.exterior if ring == 0 else poly.interiors[ring - 1]
    return np.asarray(r.coords, float)[:-1, :2]


def footprint_corners(poly, min_turn: float = CORNER_TURN) -> list:
    """[(ring, index, point)]: the corners of a footprint and of its holes (ring 0 is the outside)."""
    out = []
    for ring in range(1 + len(poly.interiors)):
        p = _ring_points(poly, ring)
        d1, d2 = p - np.roll(p, 1, axis=0), np.roll(p, -1, axis=0) - p
        turn = np.degrees(np.abs(np.arctan2(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0], np.einsum("ij,ij->i", d1, d2))))
        out += [(ring, int(i), p[i]) for i in np.flatnonzero(turn >= min_turn)]
    return out


def _run(p: np.ndarray, i: int, step: int) -> list:
    """[(index, distance along)] of the points straight on from corner *i*, going *step* (+1 or -1) round the ring."""
    n, out, total, at = len(p), [], 0.0, i
    u = None
    for _ in range(n - 1):
        nxt = (at + step) % n
        d = p[nxt] - p[at]
        length = float(np.linalg.norm(d))
        if length > 1e-9:
            v = d / length
            if u is None:
                u = v
            elif float(u @ v) < 0 or abs(u[0] * v[1] - u[1] * v[0]) > 1e-3:
                break
        total += length
        out.append((nxt, total))
        at = nxt
    return out


def _corner_frame(p, i):
    before, after = _run(p, i, -1), _run(p, i, 1)
    w1 = (p[before[-1][0]] - p[i]) / max(before[-1][1], 1e-12)
    w2 = (p[after[-1][0]] - p[i]) / max(after[-1][1], 1e-12)
    w1, w2 = w1 / np.linalg.norm(w1), w2 / np.linalg.norm(w2)
    phi = math.acos(float(np.clip(w1 @ w2, -1.0, 1.0)))
    return before, after, w1, w2, phi


def biggest_corner(poly, ring: int, index: int, style: str = "round") -> float:
    """The biggest radius (or cut) that fits between the two walls of a corner."""
    before, after, _w1, _w2, phi = _corner_frame(_ring_points(poly, ring), index)
    room = min(before[-1][1], after[-1][1])
    return room * math.tan(phi / 2) if style == "round" else room


def corner_cut(poly, ring: int, index: int, size: float, style: str = "round") -> Polygon:
    """*poly* with one corner rounded by the radius *size*, or cut off (*style* "bevel") *size* along both walls."""
    from .solid_ops import ARC_STEPS

    size = float(size)
    word = "radius" if style == "round" else "cut"
    if not math.isfinite(size) or size <= 0:
        raise ValueError(f"Type a {word} of more than 0.")
    p = _ring_points(poly, ring)
    before, after, w1, w2, phi = _corner_frame(p, index)
    if phi < math.radians(1) or phi > math.radians(179):
        raise ValueError("The walls don't turn there: pick a corner.")
    t = size / math.tan(phi / 2) if style == "round" else size
    most = biggest_corner(poly, ring, index, style)
    if size > most + 1e-6:
        raise ValueError(f"A {word} of {size:.2f} m doesn't fit that corner: its shorter wall allows up to "
                         f"{math.floor(most * 100 + 1e-6) / 100:.2f} m.")
    q = p[index]
    t1, t2 = q + w1 * t, q + w2 * t
    piece = [t1]
    if style == "round":
        c = q + (w1 + w2) / np.linalg.norm(w1 + w2) * (size / math.sin(phi / 2))
        a1, a2 = math.atan2(*(t1 - c)[::-1]), math.atan2(*(t2 - c)[::-1])
        sweep = (a2 - a1 + math.pi) % (2 * math.pi) - math.pi
        steps = max(2, int(round(ARC_STEPS * abs(sweep) / (math.pi / 2))))
        piece += [c + size * np.array([math.cos(a1 + sweep * k / steps), math.sin(a1 + sweep * k / steps)])
                  for k in range(1, steps)]
    piece.append(t2)
    gone = {index} | {k for k, d in before + after if d <= t + 1e-6}
    n = len(p)
    new = [*piece, *[p[(index + k) % n] for k in range(1, n) if (index + k) % n not in gone]]
    rings = [_ring_points(poly, r) if r != ring else np.array(new) for r in range(1 + len(poly.interiors))]
    out = Polygon(rings[0], rings[1:])
    if len(new) < 3 or not out.is_valid or out.area < MIN_AREA:
        raise ValueError(f"That {word} runs into another wall or a courtyard: use a smaller one.")
    return orient(out, 1.0)


def _upright_corners(s) -> list:
    """[(xy, way along wall 1, way along wall 2, outside corner?, z0, z1, room)] for every upright edge of solid *s*
    where two upright walls turn."""
    from .solid import _pairs

    V, N = s.vertices, s.normals()
    used = {}
    for f, face in enumerate(s.faces):
        if abs(N[f][2]) > 0.01:
            continue
        for loop in face:
            for a, b in _pairs(loop):
                used.setdefault((min(a, b), max(a, b)), []).append((f, a, b))
    out = []
    for (lo, hi), uses in used.items():
        d = V[hi] - V[lo]
        if len(uses) != 2 or np.linalg.norm(d[:2]) > 1e-6 or abs(d[2]) < 1e-6:
            continue
        n1, n2 = N[uses[0][0]], N[uses[1][0]]
        if float(n1 @ n2) > math.cos(math.radians(CORNER_TURN)):
            continue
        w, room = [], math.inf
        for f, a, b in uses:
            into = np.cross(N[f], V[b] - V[a])[:2]
            into = into / np.linalg.norm(into)
            w.append(into)
            ends = V[[i for loop in s.faces[f] for i in loop]][:, :2]
            room = min(room, float(((ends - V[lo][:2]) @ into).max()))
        z0, z1 = sorted((float(V[lo][2]), float(V[hi][2])))
        out.append((V[lo][:2].copy(), w[0], w[1], float(w[0] @ n2[:2]) < 0, z0, z1, room))
    return out


def building_corners(b) -> list:
    """[(x, y)] of the corners of a building that can be rounded one by one."""
    if b.solid is None:
        return [np.asarray(q, float) for _r, _i, q in footprint_corners(b.polygon)]
    out = []
    for q, *_ in _upright_corners(b.solid):
        if not any(np.linalg.norm(q - o) < 1e-3 for o in out):
            out.append(q)
    return out


def nearest_corner(b, xy):
    """The building's corner nearest to *xy*, or None when it has none (a round building)."""
    corners = building_corners(b)
    xy = np.asarray(xy, float)[:2]
    return min(corners, key=lambda q: float(np.linalg.norm(q - xy))) if corners else None


def _solid_corner_cut(s, xy, size: float, style: str):
    """Solid *s* with the upright corner at *xy* rounded or cut off all the way up."""
    from . import csg
    from .solid import Solid
    from .solid_ops import _fillet_piece, solid_from_mesh

    here = [c for c in _upright_corners(s) if np.linalg.norm(c[0] - xy) < 1e-3]
    if not here:
        raise ValueError("There is no upright corner there.")
    word = "radius" if style == "round" else "cut"
    V, F, _faces = s.triangles()
    mesh = (V, np.asarray(F, np.int64), None, np.zeros(len(F), np.int64))
    for q, w1, w2, outside, z0, z1, room in here:
        phi = math.acos(float(np.clip(w1 @ w2, -1.0, 1.0)))
        most = room * math.tan(phi / 2) if style == "round" else room
        if size > most + 1e-6:
            raise ValueError(f"A {word} of {size:.2f} m doesn't fit that corner: its shorter wall allows up to "
                             f"{math.floor(most * 100 + 1e-6) / 100:.2f} m.")
        r = size if style == "round" else size * math.tan(phi / 2)
        v, f, _k = Solid.from_prism(Polygon(_fillet_piece(q, w1, w2, r, style)), z0, z1).triangles()
        tool = (v, np.asarray(f, np.int64), None, np.zeros(len(f), np.int64))
        mesh = csg.csg("subtract" if outside else "union", mesh, tool)
    return solid_from_mesh(mesh[0], mesh[1])


def cut_building_corner(prj, bid: int, xy, size: float, style: str = "round"):
    """Round (or cut off, *style* "bevel") the one corner of building *bid* nearest to *xy* (one undo step). A plain
    block stays a block, its holes stay, and the paint and stickers on the other walls stay. Returns the building."""
    from .solid import FaceError

    b = prj.building(int(bid))
    if b is None:
        raise ValueError("There is no such building.")
    label = f"'{b.name}'" if b.name else f"Building #{b.id}"
    if b.id in prj.locked_items()[0]:
        raise ValueError(f"{label} is locked (its tag, its level or its group): unlock it first.")
    size = float(size)
    if not math.isfinite(size) or size <= 0:
        raise ValueError(f"Type a {'radius' if style == 'round' else 'cut'} of more than 0.")
    q = nearest_corner(b, xy)
    if q is None:
        raise ValueError(f"{label} has no corner to work on.")
    if b.solid is not None:
        try:
            return prj._face_edit(b.id, lambda s: _solid_corner_cut(s, q, size, style))
        except FaceError:
            raise ValueError("That corner couldn't be made into a closed shape: use a smaller size.") from None
    ring, index, _p = min(footprint_corners(b.polygon), key=lambda c: float(np.linalg.norm(c[2] - q)))
    nb = replace(b, polygon=corner_cut(b.polygon, ring, index, size, style))  # may raise: nothing changed yet
    prj.checkpoint()
    prj.buildings = [nb if x.id == b.id else x for x in prj.buildings]
    prj._migrate_face_textures(b, nb)
    prj._sync_merged_face_textures(b.id)
    prj._rebuild()
    return prj.building(b.id)


# =========================================================================== dividing an edge
def parts_for(length: float, want: float, is_length: bool) -> int:
    """How many equal parts: *want* itself, or (a length) as many as make every part no longer than *want*."""
    want = float(want)
    if not math.isfinite(want) or want <= 0:
        raise ValueError("Type a number of parts like 4, or a length like 2.5m.")
    n = int(math.ceil(float(length) / want - 1e-6)) if is_length else int(round(want))
    if not is_length and abs(n - want) > 1e-9:
        raise ValueError("Type a whole number of parts like 4, or a length like 2.5m.")
    if n < 2:
        raise ValueError(f"The edge is {length:.2f} m long: that leaves it in one part. Type a shorter length."
                         if is_length else "Type 2 parts or more.")
    if n > MAX_PARTS:
        raise ValueError(f"That makes {n:,} parts: {MAX_PARTS:,} at most.")
    return n


def divide_edge(prj, a, b, parts: int) -> int:
    """Guide points between *a* and *b* that divide it in *parts* equal parts (one undo step); how many are new (a
    place that has a guide point already doesn't get another)."""
    a, b = np.asarray(a, float)[:3], np.asarray(b, float)[:3]
    if np.linalg.norm(b - a) < 1e-6:
        raise ValueError("That edge has no length.")
    new = [a + (b - a) * k / int(parts) for k in range(1, int(parts))]
    have = np.array([np.asarray(q, float)[:3] for q in prj.guide_points]).reshape(-1, 3)
    new = [q for q in new if not len(have) or np.linalg.norm(have - q, axis=1).min() > 1e-4]
    if new:
        prj.checkpoint()
        prj.guide_points.extend(new)
    return len(new)


def edge_near(b, point, solid=None, face: int | None = None) -> tuple:
    """The edge (a, b) nearest to *point*: of face *face* of *solid*, or of building *b*'s footprint at its base."""
    p = np.asarray(point, float)
    if solid is not None and face is not None:
        loops = [np.asarray(solid.vertices, float)[loop] for loop in solid.faces[face]]
    else:
        p = np.array([p[0], p[1], b.base_z])
        loops = [np.column_stack([_ring_points(b.polygon, r), np.full(len(_ring_points(b.polygon, r)), b.base_z)])
                 for r in range(1 + len(b.polygon.interiors))]
    best = None
    for loop in loops:
        for q0, q1 in zip(loop, np.roll(loop, -1, axis=0)):
            d = q1 - q0
            t = float(np.clip((p - q0) @ d / max(float(d @ d), 1e-18), 0.0, 1.0))
            dist = float(np.linalg.norm(p - q0 - t * d))
            if best is None or dist < best[0] - 1e-9:
                best = (dist, q0.copy(), q1.copy())
    return best[1], best[2]


# =========================================================================== everything that touches
def _building_triangles(b) -> tuple:
    from .solid_ops import mesh_of_building

    V, F = mesh_of_building(b)[:2]
    if b.roof is not None:
        v, f, _k = b.roof.solid.triangles()
        F = np.vstack([F, np.asarray(f, np.int64) + len(V)])
        V = np.vstack([V, v])
    return np.asarray(V, float), np.asarray(F, np.int64)


def _near_part(V, F, lo, hi) -> np.ndarray:
    """(n, 3, 3) the triangles that reach into the box."""
    if not len(F):
        return np.zeros((0, 3, 3))
    T = V[F]
    keep = (T.min(axis=1) <= hi).all(axis=1) & (T.max(axis=1) >= lo).all(axis=1)
    return T[keep]


def _locator(T):
    from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
    from vtkmodules.vtkCommonDataModel import vtkStaticCellLocator

    from . import _vtk as vtk

    n = len(T)
    pts = vtk.vtkPoints()
    pts.SetData(numpy_to_vtk(np.ascontiguousarray(T.reshape(-1, 3)), deep=True))
    cells = vtk.vtkCellArray()
    cells.SetData(3, numpy_to_vtkIdTypeArray(np.arange(3 * n, dtype=np.int64), deep=True))
    mesh = vtk.vtkPolyData()
    mesh.SetPoints(pts)
    mesh.SetPolys(cells)
    loc = vtkStaticCellLocator()
    loc.SetDataSet(mesh)
    loc.BuildLocator()
    return loc, mesh


def _touches_one_way(T, loc, tol, most=6000) -> bool:
    """Does a corner of triangles *T* lie on the located surface, or one of their edges go through it?"""
    from vtkmodules.vtkCommonCore import reference
    from vtkmodules.vtkCommonDataModel import vtkGenericCell

    pts = np.unique(np.round(T.reshape(-1, 3), 6), axis=0)
    pts = pts[:: max(1, len(pts) // most)]
    cell, close = vtkGenericCell(), [0.0, 0.0, 0.0]
    cid, sid, d2 = reference(0), reference(0), reference(0.0)
    for p in pts:
        if loc.FindClosestPointWithinRadius(p, tol, close, cell, cid, sid, d2):
            return True
    E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    E = E[:: max(1, len(E) // most)]
    t, x, pc = reference(0.0), [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    return any(loc.IntersectWithLine(p, q, 1e-6, t, x, pc, sid) for p, q in E)


def meshes_touch(a, b, tol: float = TOUCH) -> bool:
    """Do two triangle meshes (vertices, faces) touch or go through each other?"""
    (Va, Fa), (Vb, Fb) = a, b
    if not len(Fa) or not len(Fb):
        return False
    lo = np.maximum(Va.min(axis=0), Vb.min(axis=0)) - tol
    hi = np.minimum(Va.max(axis=0), Vb.max(axis=0)) + tol
    if (lo > hi).any():
        return False
    Ta, Tb = _near_part(Va, Fa, lo, hi), _near_part(Vb, Fb, lo, hi)
    if not len(Ta) or not len(Tb):
        return False
    la, keep_a = _locator(Ta)
    lb, keep_b = _locator(Tb)
    return _touches_one_way(Ta, lb, tol) or _touches_one_way(Tb, la, tol)


def touching_items(prj, bids, mids, skip_b=(), skip_m=(), context=None, tol: float = TOUCH) -> tuple:
    """(building ids, model ids): the selection, all that touches it, all that touches those, and so on. A thing in
    a closed group brings its whole group (*context*: the open group). *skip_b* / *skip_m* (hidden things, the ground
    photo) are left out, and nothing spreads through them."""
    skip_b, skip_m = set(skip_b), set(skip_m)
    builds = {b.id: b for b in prj.buildings if b.id not in skip_b}
    models = {m.id: m for m in prj.models if m.id not in skip_m}
    ids = list(builds)
    tree = shapely.STRtree([builds[i].polygon for i in ids])
    box = {i: (np.asarray(m.bounds()[0], float), np.asarray(m.bounds()[1], float)) for i, m in models.items()}
    mesh = {}

    def z_of(b):
        return float(b.base_z), float(b.roof_z if b.top_z is None else max(b.top_z, b.roof_z))

    def box_of(kind, i):
        if kind == "m":
            return box[i]
        b = builds[i]
        geom = b.polygon if b.roof is None else b.polygon.union(b.roof.outline).envelope
        x0, y0, x1, y1 = geom.bounds
        z0, z1 = z_of(b)
        if b.roof is not None:
            v = np.asarray(b.roof.solid.vertices, float)
            (x0, y0, _z), (x1, y1, _t) = np.minimum((x0, y0, z0), v.min(axis=0)), np.maximum((x1, y1, z1), v.max(axis=0))
        return np.array([x0, y0, z0]), np.array([x1, y1, z1])

    def mesh_of(kind, i):
        if (kind, i) not in mesh:
            mesh[kind, i] = _building_triangles(builds[i]) if kind == "b" else models[i].world_mesh()
        return mesh[kind, i]

    owner = prj.attached
    start = [("b", int(i)) for i in bids if int(i) in builds] + [("m", int(i)) for i in mids if int(i) in models]
    seen, todo = set(), []

    def take(kind, i):
        gid = prj.pick_target("building" if kind == "b" else "model", i, context) if prj.groups else None
        things = [(kind, i)]
        if gid is not None:
            gb, gm = prj.group_items(gid)
            things = [("b", x) for x in gb if x in builds] + [("m", x) for x in gm if x in models]
        for t in things:
            if t not in seen:
                seen.add(t)
                todo.append(t)

    for t in start:
        take(*t)
    while todo:
        kind, i = todo.pop()
        lo, hi = box_of(kind, i)
        if kind == "b":
            b = builds[i]
            z0, z1 = z_of(b)
            for k in tree.query(b.polygon.buffer(tol), predicate="intersects"):
                o = ids[int(k)]
                w0, w1 = z_of(builds[o])
                if ("b", o) not in seen and w0 <= z1 + tol and w1 >= z0 - tol:
                    take("b", o)
            for m, bid in owner.items():  # made on this building (a curtain wall, a pipe)
                if bid == i and m in models and ("m", m) not in seen:
                    take("m", m)
        else:
            if owner.get(i) in builds and ("b", owner[i]) not in seen:
                take("b", owner[i])
            for o in ids:
                if ("b", o) not in seen:
                    olo, ohi = box_of("b", o)
                    if (olo <= hi + tol).all() and (ohi >= lo - tol).all() and meshes_touch(
                            mesh_of("m", i), mesh_of("b", o), tol):
                        take("b", o)
        for o, (olo, ohi) in box.items():
            if ("m", o) not in seen and (olo <= hi + tol).all() and (ohi >= lo - tol).all() \
                    and meshes_touch(mesh_of(kind, i), mesh_of("m", o), tol):
                take("m", o)
    return {i for k, i in seen if k == "b"}, {i for k, i in seen if k == "m"}


# =========================================================================== the same shape
def _unique_points(p, tol=1e-4) -> np.ndarray:
    p = np.asarray(p, float).reshape(-1, 3)
    return p[np.sort(np.unique(np.round(p / tol).astype(np.int64), axis=0, return_index=True)[1])] if len(p) else p


def _building_points(b) -> tuple:
    """(points with the footprint's middle at 0, 0 and the base at 0, how many are the walls')."""
    from .project import _solid_of
    from .sketchup_shapes import _clean_ring

    if b.solid is None:  # points in the middle of a straight wall don't make another shape
        xy = np.vstack([_clean_ring(r.coords) for r in (b.polygon.exterior, *b.polygon.interiors)])
        pts = np.vstack([np.column_stack([xy, np.full(len(xy), z)]) for z in (b.base_z, b.roof_z)])
    else:
        pts = np.asarray(_solid_of(b).vertices, float)
    walls = _unique_points(pts)
    if b.roof is not None:
        pts = np.vstack([walls, _unique_points(b.roof.solid.vertices)])
    else:
        pts = walls
    c = b.polygon.centroid
    return pts - (c.x, c.y, b.base_z), len(walls)


def same_points(A, B, tol: float = SAME) -> bool:
    """Is *B* the points *A* turned about the upright axis (or also flipped)? Both have their middle at 0, 0."""
    from scipy.spatial import cKDTree

    if len(A) != len(B) or not len(A):
        return False
    ra, rb = np.hypot(A[:, 0], A[:, 1]), np.hypot(B[:, 0], B[:, 1])
    if np.abs(np.sort(ra) - np.sort(rb)).max() > tol or np.abs(np.sort(A[:, 2]) - np.sort(B[:, 2])).max() > tol:
        return False
    tree = cKDTree(A)
    k = int(np.argmax(ra))
    tries = np.flatnonzero((np.abs(rb - ra[k]) <= tol) & (np.abs(B[:, 2] - A[k, 2]) <= tol))
    for flip in (1.0, -1.0):
        P = B * (1.0, flip, 1.0)
        for j in tries:
            t = math.atan2(A[k, 1], A[k, 0]) - math.atan2(P[j, 1], P[j, 0])
            c, s = math.cos(t), math.sin(t)
            Q = np.column_stack([c * P[:, 0] - s * P[:, 1], s * P[:, 0] + c * P[:, 1], P[:, 2]])
            d, near = tree.query(Q, distance_upper_bound=2 * tol)
            if np.isfinite(d).all() and len(np.unique(near)) == len(A):
                return True
    return False


def _sizes(matrix) -> np.ndarray:
    return np.linalg.svd(np.asarray(matrix, float)[:3, :3], compute_uv=False)


def _same_part(p, q) -> bool:
    return p is q or (np.shape(p.vertices) == np.shape(q.vertices) and np.shape(p.faces) == np.shape(q.faces)
                      and (p.vertices is q.vertices or np.allclose(p.vertices, q.vertices, atol=1e-4))
                      and (p.faces is q.faces or np.array_equal(p.faces, q.faces)))


class _Shapes:
    """Compares items of one project, keeping what it worked out."""

    def __init__(self, prj, most: int = 20000):
        self.prj, self.most, self.kept = prj, most, {}

    def building(self, b):
        if ("b", b.id) not in self.kept:
            self.kept["b", b.id] = _building_points(b)
        return self.kept["b", b.id]

    def model(self, m):
        if ("m", m.id) not in self.kept:
            v = _unique_points(m.world_mesh()[0])
            if len(v):
                v = v - (*v[:, :2].mean(axis=0), v[:, 2].min())
            self.kept["m", m.id] = v
        return self.kept["m", m.id]

    def same_buildings(self, a, b) -> bool:
        if a is b:
            return True
        if (abs(a.polygon.area - b.polygon.area) > SAME * a.polygon.length or (a.roof is None) != (b.roof is None)
                or abs(a.height - b.height) > SAME or len(a.polygon.interiors) != len(b.polygon.interiors)):
            return False
        (pa, na), (pb, nb) = self.building(a), self.building(b)
        return na == nb and same_points(pa, pb)

    def same_models(self, a, b) -> bool:
        if a is b:
            return True
        if len(a.parts) == len(b.parts) and all(_same_part(p, q) for p, q in zip(a.parts, b.parts)):
            return bool(np.allclose(_sizes(a.matrix), _sizes(b.matrix), rtol=1e-3))
        n = [sum(len(p.vertices) for p in m.parts) for m in (a, b)]
        f = [sum(len(p.faces) for p in m.parts) for m in (a, b)]
        if n[0] != n[1] or f[0] != f[1] or n[0] > self.most:
            return False
        return same_points(self.model(a), self.model(b))

    def same_groups(self, g, h) -> bool:
        if g.id == h.id:
            return True
        if g.definition or h.definition:
            return g.definition == h.definition and bool(np.allclose(_sizes(g.matrix), _sizes(h.matrix), rtol=1e-3))
        prj = self.prj
        (gb, gm), (hb, hm) = prj.group_items(g.id), prj.group_items(h.id)
        if len(gb) != len(hb) or len(gm) != len(hm):
            return False
        left_b, left_m = [prj.building(i) for i in hb], [prj.model(i) for i in hm]
        for mine, left, same in (([prj.building(i) for i in gb], left_b, self.same_buildings),
                                 ([prj.model(i) for i in gm], left_m, self.same_models)):
            for x in mine:
                k = next((k for k, y in enumerate(left) if same(x, y)), None)
                if k is None:
                    return False
                left.pop(k)

        def spread(bids, mids):  # how far apart the things in the group are
            c = [(prj.building(i).polygon.centroid.x, prj.building(i).polygon.centroid.y, prj.building(i).base_z)
                 for i in bids] + [tuple(np.mean(prj.model(i).bounds(), axis=0)) for i in mids]
            c = np.array(c, float)[:40]
            return np.sort(np.linalg.norm(c[:, None] - c[None], axis=2).ravel())

        return bool(np.allclose(spread(gb, gm), spread(hb, hm), atol=2.5 * SAME))


def same_shape_items(prj, bids, mids, skip_b=(), skip_m=(), context=None) -> tuple:
    """(building ids, model ids) of everything with the shape and size of one of the selected things, wherever it
    stands and however it is turned (a flipped one counts too). A group is compared as a whole."""
    shapes = _Shapes(prj)

    def things(bs, ms):
        out = {}
        for kind, ids in (("building", bs), ("model", ms)):
            for i in ids:
                if prj.groups and not prj.is_inside(kind, i, context):
                    continue
                gid = prj.pick_target(kind, i, context) if prj.groups else None
                out[("g", gid) if gid is not None else (kind[0], i)] = True
        return list(out)

    get = {"g": prj.group, "b": prj.building, "m": prj.model}
    same = {"g": shapes.same_groups, "b": shapes.same_buildings, "m": shapes.same_models}
    wanted = things([int(i) for i in bids], [int(i) for i in mids])
    everything = things([b.id for b in prj.buildings if b.id not in set(skip_b)],
                        [m.id for m in prj.models if m.id not in set(skip_m)])
    out_b, out_m = set(), set()
    for kind, i in everything:
        if any(k == kind and same[kind](get[kind](j), get[kind](i)) for k, j in wanted):
            if kind == "g":
                gb, gm = prj.group_items(i)
                out_b |= gb
                out_m |= gm
            else:
                (out_b if kind == "b" else out_m).add(i)
    return out_b, out_m


# =========================================================================== components
def _unscaled(matrix) -> np.ndarray:
    """The same axes, each 1 long and square to the others (a flipped copy stays flipped)."""
    m = np.array(matrix, float)
    x, y, z = m[:3, 0], m[:3, 1], m[:3, 2]
    x = x / np.linalg.norm(x)
    y = y - (y @ x) * x
    y = y / np.linalg.norm(y)
    z = z - (z @ x) * x - (z @ y) * y
    m[:3, 0], m[:3, 1], m[:3, 2] = x, y, z / np.linalg.norm(z)
    return m


def group_scale(g) -> tuple | None:
    """(red, green, blue) scale of a group or component copy, or None when it is at its own size."""
    m = np.asarray(g.matrix, float)
    if np.allclose(m[:3, :3], _unscaled(m)[:3, :3], atol=1e-6):
        return None
    return tuple(float(v) for v in np.linalg.norm(m[:3, :3], axis=0))


def _check_group(prj, gid):
    g = prj.group(gid)
    if g is None:
        raise ValueError("Select a group or a component first.")
    lb, lm = prj.locked_items()
    gb, gm = prj.group_items(g.id)
    if g.locked or gb & lb or gm & lm:
        raise ValueError(f"{prj.group_label(g.id)} is locked, or something in it is: unlock it first.")
    return g


def _sync_around(prj, gid):
    """The component copies around group *gid* give the change inside them to their other copies."""
    for x in prj.group_chain(gid)[1:]:
        prj.sync_definition(x)


def reset_scale(prj, gid) -> bool:
    """Put a scaled group or component copy back at its own size, about its origin (one undo step)."""
    g = _check_group(prj, gid)
    if group_scale(g) is None:
        return False
    bids, mids = prj.group_items(g.id)
    a = _unscaled(g.matrix) @ np.linalg.inv(g.matrix)
    prj._transform_items(bids, mids, lambda _base: a, True, None)
    _sync_around(prj, g.id)
    return True


def own_scale(prj, gid) -> bool:
    """The size a copy has now becomes the component's own size, so new copies come at this size (one undo step).
    Nothing in the model changes its size: the other copies only count their scale from the new one."""
    from .groups import content_signature

    g = _check_group(prj, gid)
    if group_scale(g) is None:
        return False
    unit, scale = _unscaled(g.matrix), group_scale(g)
    back = np.linalg.inv(g.matrix) @ unit  # from the new axes to the old ones
    prj.checkpoint()
    if not g.is_component:
        g.matrix = unit
        _sync_around(prj, g.id)
        return True
    name = g.definition
    for other in prj.instances(name):
        other.matrix = np.asarray(other.matrix, float) @ back
    g.matrix = unit
    content = prj._pack(g.id)
    out = []
    for d in prj.definitions:
        if d.name == name:
            d = replace(d, content=content, signature=content_signature(content),
                        attributes=designs.scaled_hole(d.attributes, scale))
        elif any(r.get("definition") == name for r in d.content.get("groups", [])):  # copies inside other components
            c = dict(d.content, groups=[dict(r, matrix=np.asarray(r["matrix"], float) @ back)
                                        if r.get("definition") == name else r for r in d.content["groups"]])
            d = replace(d, content=c, signature=content_signature(c))
        out.append(d)
    prj.definitions = out
    _sync_around(prj, g.id)
    return True


def _definitions_in(prj, name) -> set:
    """The component and every component inside it."""
    out, todo = set(), [name]
    while todo:
        n = todo.pop()
        d = prj.definition(n)
        if n in out or d is None:
            continue
        out.add(n)
        todo += [r["definition"] for r in d.content.get("groups", []) if r.get("definition")]
    return out


def swap_components(prj, gids, name: str, every: bool = False) -> list:
    """Put component *name* where the copies *gids* are, each keeping its place, turn and scale (one undo step); with
    *every*, all copies in the model of the components picked, those inside other components too. Returns the ids of
    the groups swapped. Raises ValueError, with nothing changed, when one of them can't be."""
    from .groups import _upright

    d = prj.definition(name)
    if d is None:
        raise ValueError(f"There is no component called '{name}'.")
    picked = [prj.group(i) for i in gids]
    picked = [g for g in picked if g is not None and g.is_component]
    if not picked:
        raise ValueError("Select one or more copies of a component first.")
    if every:
        names = {g.definition for g in picked}
        picked = [g for g in prj.groups if g.definition in names]
    picked = [g for g in picked if g.definition != name]
    if not picked:
        raise ValueError(f"Those are copies of '{name}' already.")
    inside = _definitions_in(prj, name)
    for g in picked:
        _check_group(prj, g.id)
        if inside & prj._definitions_around(g.parent):
            raise ValueError(f"'{name}' can't go inside a copy of itself.")
        if d.content.get("buildings") and not _upright(g.matrix):
            raise ValueError(f"'{name}' has buildings in it, so it must stand upright: {prj.group_label(g.id)} is "
                             "tilted.")
    prj.checkpoint()
    done, left = [], [g.id for g in picked]
    while left:
        gid = left.pop(0)
        g = prj.group(gid)
        if g is None or g.definition == name:
            continue  # it was in a copy of another component that followed an earlier swap
        old = prj.definition(g.definition)
        gone = prj.group_items(gid)[0]
        holes = door_holes.start(prj, *prj._all_in([gid]))
        prj._clear_group(g)
        for bid in gone:
            prj.geotiff_follow_surfaces.pop(bid, None)
        if old is None or old.glue != d.glue:
            g.glue_axis = prj._glue_axis_of(d)
        g.definition = name
        prj._unpack_into(g, d.content)
        door_holes.made_again(prj, holes, *prj._all_in([gid]))
        done.append(gid)
        if g.parent is not None:
            _sync_around(prj, gid)
    prj._after_group_change()
    return [i for i in done if prj.group(i) is not None]


# =========================================================================== cut: all that was there comes back
def cut_extras(prj, bids, mids) -> dict:
    """What the clipboard's copy leaves out: the dimensions on these things, the surfaces that follow the map photo
    and the finishes (gloss, metal) put on them."""
    from . import dimensions as dims

    bids, mids = set(bids), prj._with_attached(bids, mids)
    return {"dimensions": [dims.copy_dimension(prj.dimensions[i]) for i in prj._owned_dimensions(bids, mids)],
            "follow": {b: set(s) for b, s in prj.geotiff_follow_surfaces.items() if b in bids},
            "finishes": {k: dict(v) for k, v in prj.pbr_overrides.items() if _finish_of(k, bids, mids)}}


def _finish_of(key, bids, mids):
    """("building" / "model", id) when the finish *key* is for one of these things."""
    part = str(key).split(":")
    if len(part) > 1 and part[1].isdigit() and int(part[1]) in {"building": bids, "model": mids}.get(part[0], ()):
        return part[0], int(part[1])
    return None


def drop_finishes(prj, extras):
    """Finishes are kept by number: without their things they would go to the next thing that gets the number."""
    for k in extras["finishes"]:
        prj.pbr_overrides.pop(k, None)


def put_extras(prj, extras: dict | None, bmap: dict, mmap: dict, shift) -> int:
    """Put back :func:`cut_extras` on the pasted things (*bmap*, *mmap*: old number -> new), moved by *shift*. No undo
    step of its own (it belongs to the paste). How many things it put back."""
    from . import dimensions as dims

    if not extras:
        return 0
    n = 0
    a = np.eye(4)
    a[:3, 3] = shift
    for d in extras["dimensions"]:
        kind, i = d["owner"][0], d["owner"][1]
        new = (bmap if kind == "b" else mmap).get(i)
        if new is not None:
            moved = dims.transformed(d, a)
            prj.dimensions.append(dims.copy_dimension(dict(moved, owner=(kind, new))))
            n += 1
    for b, s in extras["follow"].items():
        if b in bmap:
            prj.geotiff_follow_surfaces[bmap[b]] = set(s)
            n += 1
    for k, v in extras["finishes"].items():
        kind, i = _finish_of(k, bmap, mmap) or (None, None)
        if kind is not None:
            part = k.split(":", 2)
            part[1] = str((bmap if kind == "building" else mmap)[i])
            prj.pbr_overrides[":".join(part)] = dict(v)
            n += 1
    return n


# =========================================================================== looking straight at a face
def face_view(points, normal, up=None) -> tuple:
    """(middle, way out, up, width, height) to look straight at a flat face with corner *points*."""
    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    want = np.array([0.0, 0.0, 1.0])
    if abs(n[2]) > 0.95:  # a floor or a flat roof: the way that is up now (or green) goes up
        want = np.array([0.0, 1.0, 0.0]) if up is None else np.asarray(up, float)
        if np.linalg.norm(want - (want @ n) * n) < 0.1:
            want = np.array([0.0, 1.0, 0.0])
    v = want - (want @ n) * n
    v = v / np.linalg.norm(v)
    u = np.cross(v, n)
    p = np.asarray(points, float).reshape(-1, 3)
    s, t, out = p @ u, p @ v, p @ n
    c = u * (s.min() + s.max()) / 2 + v * (t.min() + t.max()) / 2 + n * out.max()
    return c, n, v, float(np.ptp(s)), float(np.ptp(t))


def nearest_wall(solid, eye) -> int | None:
    """The wall of *solid* that faces *eye* and is nearest to it (slivers are left out); None without walls."""
    eye = np.asarray(eye, float)
    N = solid.normals()
    walls = [f for f in range(len(solid.faces)) if abs(N[f][2]) < 0.3]
    if not walls:
        return None
    area = {f: solid.polygon2d(f)[0].area for f in walls}
    big = max(area.values())
    walls = [f for f in walls if area[f] >= 0.1 * big]

    def away(f):
        d = eye - solid.centroid(f)
        return float(N[f] @ d), float(np.linalg.norm(d))

    facing = [f for f in walls if away(f)[0] > 1e-6]
    return min(facing or walls, key=lambda f: away(f)[1])


def inside_or_near(b, xy, reach: float) -> float:
    """How far *xy* is from building *b*'s footprint (0 in it), or inf beyond *reach*."""
    d = b.polygon.distance(Point(float(xy[0]), float(xy[1])))
    return d if d <= reach else math.inf
