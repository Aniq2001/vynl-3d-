"""What the Eraser does to one line of a building or of a drawn flat face (no Qt; the clicks are ui/erase_edges.py).

The line goes, never the whole block: where two blocks meet flush it goes by joining them into one, any other line of a
block is hidden (the faces each side of it stay). A side of a drawn flat face opens the face: its other sides stay as
lines; a side two flat faces share makes one face of them.

Also here: a flat face on the ground pulled up by Push/Pull becomes a plain block (``settled_block``)."""
from __future__ import annotations

import math
import re
from dataclasses import replace

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

from . import face_make
from . import lines3d as ln
from .solid import Solid, _polygons, face_axes, mark_key

ON = 2e-3  # m: this near a line or a plane is on it
PROBE = 0.01  # m: how far beside the line the other block's face is looked for
CURVE = 20.0  # degrees: sides of a drawn face that turn less than this are one curve


# ---------------------------------------------------------------------------------------------- lines of blocks
def _flat(s: Solid, f: int) -> tuple:
    """(a point of face *f*, its axes u and v, its normal, its Polygon along them)."""
    n = s.normal(f)
    u, v = face_axes(n)
    o = s.vertices[s.faces[f][0][0]]
    loops = [np.column_stack([(s.vertices[loop] - o) @ u, (s.vertices[loop] - o) @ v]) for loop in s.faces[f]]
    return o, u, v, n, Polygon(loops[0], loops[1:])


def _edges_at(s: Solid, q, way) -> list:
    """The edges (a, b) of *s* that go through *q* along the direction *way*."""
    V = s.vertices
    pairs = np.array(list(s.edges()), int).reshape(-1, 2)
    if not len(pairs):
        return []
    A, B = V[pairs[:, 0]], V[pairs[:, 1]]
    d = B - A
    size = np.maximum(np.linalg.norm(d, axis=1), 1e-12)
    t = np.clip(((q - A) * d).sum(axis=1) / size ** 2, 0.0, 1.0)
    off = np.linalg.norm(A + d * t[:, None] - q, axis=1)
    along = np.abs((d / size[:, None]) @ way)
    return [(A[i].copy(), B[i].copy()) for i in np.flatnonzero((off <= ON) & (along > 0.9999))]


def _whole_curve(s: Solid, rows) -> list:
    """The edges *rows* of *s* with the rest of the curve they are part of (a round block's rim goes at once, as one
    curve does in SketchUp); a straight line stays alone."""
    if not rows:
        return rows
    V, at = s.vertices, {}
    for i, j in s.edges():
        at.setdefault(i, []).append(j)
        at.setdefault(j, []).append(i)
    start = {mark_key(*r) for r in rows}
    todo = [(i, j) for i, j in s.edges() if mark_key(V[i], V[j]) in start]
    seen = {(min(e), max(e)) for e in todo}
    low, high = math.cos(math.radians(CURVE)), math.cos(math.radians(0.5))
    while todo:
        i, j = todo.pop()
        for a, b in ((i, j), (j, i)):
            way = (V[b] - V[a]) / max(float(np.linalg.norm(V[b] - V[a])), 1e-12)
            for c in at[b]:
                e = (min(b, c), max(b, c))
                if c == a or e in seen:
                    continue
                turn = float((V[c] - V[b]) @ way) / max(float(np.linalg.norm(V[c] - V[b])), 1e-12)
                if low < turn < high:
                    seen.add(e)
                    todo.append((b, c))
    return [(V[i].copy(), V[j].copy()) for i, j in seen]


def flush_neighbour(prj, bid: int, q, way, others) -> int | None:
    """The building of *others* whose face goes on flat from a face of building *bid* across the line through *q*
    along *way*: without that line the two are one surface."""
    from .project import _solid_of

    q, way = np.asarray(q, float), np.asarray(way, float)
    mine = prj.building(bid)
    if mine is None or mine.roof is not None:
        return None
    s = _solid_of(mine)
    places = []
    for f in range(len(s.faces)):
        o, u, v, n, poly = _flat(s, f)
        if abs(float((q - o) @ n)) > ON or abs(float(way @ n)) > 1e-3:
            continue
        p = Point(float((q - o) @ u), float((q - o) @ v))
        if poly.boundary.distance(p) > ON:
            continue
        side = np.cross(n, way)
        for sign in (1.0, -1.0):
            r = q + sign * PROBE * side
            if not poly.contains(Point(float((r - o) @ u), float((r - o) @ v))):
                places.append((r, n))
    if not places:
        return None
    for i in others:
        b = prj.building(i)
        if b is None or b.id == bid or b.roof is not None:
            continue
        t = _solid_of(b)
        normals = t.normals()
        for r, n in places:
            for f in np.flatnonzero(normals @ n > 0.99999):
                o, u, v, _n, poly = _flat(t, int(f))
                if abs(float((r - o) @ n)) <= ON and poly.contains(Point(float((r - o) @ u), float((r - o) @ v))):
                    return int(b.id)
    return None


def plain_again(prj, bid: int) -> bool:
    """Building *bid* made of faces that are only a straight block: a plain block once more (as if drawn so)."""
    b = prj.building(bid)
    nb = None if b is None or prj.building_face_textures.get(b.id) else _as_block(b)
    if nb is None:
        return False
    prj.buildings = [nb if x.id == b.id else x for x in prj.buildings]
    prj._rebuild()
    return True


def _as_block(b):
    s = b.solid
    if s is None or b.roof is not None or s.marks or s.zones or not s.is_closed():
        return None
    z = s.vertices[:, 2]
    if b.roof_z - b.base_z < 1e-6 or float(np.minimum(abs(z - b.base_z), abs(z - b.roof_z)).max()) > 1e-6:
        return None
    p = Solid.from_prism(b.polygon, b.base_z, b.roof_z)
    if len(p.faces) != len(s.faces) or len(p.vertices) != len(s.vertices):
        return None
    if abs(p.volume() - s.volume()) > 1e-6 * max(1.0, p.volume()):
        return None
    return replace(b, solid=None, top_z=None)


def join_blocks(prj, bid: int, other: int) -> int:
    """Two buildings that touch made one (one undo step); the first keeps its number, name and look. Its id."""
    from . import solid_ops
    from .project import _with_solid

    plan = solid_ops.prepare(prj, "union", ("b", int(bid)), ("b", int(other)))  # (raises before anything changes)
    solid_ops.solid_from_mesh(*plan["result"][:2])
    with solid_ops._OneStep(prj):
        got = solid_ops.apply(prj, plan)
        for i in got["buildings"]:
            b = prj.building(i)
            if b is not None and b.solid is not None:  # no corner left in the middle of a straight edge
                s = b.solid._strip_collinear()
                if len(s.vertices) < len(b.solid.vertices) and s.is_closed():
                    nb = _with_solid(b, s)
                    prj.buildings = [nb if x.id == i else x for x in prj.buildings]
                    prj._migrate_face_textures(b, nb)
            plain_again(prj, i)
    return int(got["buildings"][0]) if got["buildings"] else 0


def hide_line(prj, bids, q, way) -> int:
    """The line through *q* along *way* hidden on the walls and roofs of the buildings *bids* (one undo step): the
    blocks stay whole. How many edges it was."""
    from .project import _solid_of, _with_solid

    q, way, n, new = np.asarray(q, float), np.asarray(way, float), 0, {}
    for i in bids:
        b = prj.building(i)
        if b is None:
            continue
        nb = b
        s = _solid_of(b)
        rows = _whole_curve(s, _edges_at(s, q, way))
        if rows:
            s = s.with_marks({**(s.marks or {}), **{mark_key(*r): "hidden" for r in rows}})
            top = b.top_z
            nb = replace(_with_solid(b, s), top_z=top) if b.roof is not None else _with_solid(b, s)
        if b.roof is not None:
            r = b.roof.solid
            more = _whole_curve(r, _edges_at(r, q, way))
            if more:
                r = r.with_marks({**(r.marks or {}), **{mark_key(*e): "hidden" for e in more}})
                nb = replace(nb, roof=replace(b.roof, solid=r))
            rows += more
        if rows:
            n += len(rows)
            new[b.id] = (b, nb)
    if not new:
        return 0
    prj.checkpoint()
    prj.buildings = [new[x.id][1] if x.id in new else x for x in prj.buildings]
    for b, nb in new.values():
        prj._migrate_face_textures(b, nb)
    prj._rebuild()
    return n


def erase_line(prj, bid: int, a, b, q, others=(), *, hide: bool = True) -> str:
    """The line from *a* to *b* of building *bid* erased where it was clicked, at *q* (one undo step). *others*: the
    buildings that may be joined to it. "joined" | "hidden" | "" (there is no such line). With *hide* False a line
    that joins nothing is left as it is: "crease" (the Eraser then takes it with its two faces, as SketchUp)."""
    a, b, q = (np.asarray(p, float) for p in (a, b, q))
    size = float(np.linalg.norm(b - a))
    if size < 1e-9:
        return ""
    way = (b - a) / size
    near = [i for i in others if i != bid and prj.building(i) is not None
            and prj.building(i).polygon.distance(Point(float(q[0]), float(q[1]))) <= 2 * ON]
    other = flush_neighbour(prj, bid, q, way, near)
    if other is not None:
        try:
            join_blocks(prj, min(bid, other), max(bid, other))
            return "joined"
        except ValueError:
            pass  # (they don't make one closed shape: the line is hidden instead)
    if not hide:
        return "crease"
    return "hidden" if hide_line(prj, [bid, *near], q, way) else ""


def followed_marks(old: Solid, new: Solid) -> dict | None:
    """The hidden and softened lines of *old* on *new*, the same block with a face moved: lines whose ends moved, or
    that got longer or shorter, keep their look."""
    if not old.marks:
        return None
    out = dict(new.carried_marks(old.marks) or {})
    if len(old.vertices) == len(new.vertices) and old.faces == new.faces:
        for i, j in old.edges():
            kind = old.marks.get(mark_key(old.vertices[i], old.vertices[j]))
            if kind is not None:
                out[mark_key(new.vertices[i], new.vertices[j])] = kind
        return out or None
    for (p, q), kind in old.marks.items():
        p, q = np.array(p), np.array(q)
        size = float(np.linalg.norm(q - p))
        if size > 1e-6:
            for e in _edges_at(new, (p + q) / 2, (q - p) / size):
                out.setdefault(mark_key(*e), kind)
    return out or None


# ---------------------------------------------------------------------------------------------- a face pulled up
def is_level_sheet(b) -> bool:
    """Is the building only one level face (drawn on the ground, not pulled up yet)?"""
    s = None if b is None else b.solid
    return s is not None and b.roof is None and len(s.faces) == 1 and abs(float(s.normal(0)[2])) > 0.99999


def settled_block(prj, bid: int, base_z: float):
    """Building *bid* was a level face at *base_z* and has just been pulled up or down: a plain block, named and
    standing as one drawn as a block would be (nothing shows under it on uneven ground)."""
    b = prj.building(bid)
    if prj.building_face_textures.get(b.id):
        return b
    nb = _as_block(b)
    if nb is None:
        return b
    if re.fullmatch(r"Face(\s*\(?\d+\)?)?", nb.name or ""):
        nb = replace(nb, name="")
    if prj.active_storey() is None and abs(nb.base_z - base_z) < 1e-6:
        c = nb.polygon.representative_point()
        every, prj.buildings = prj.buildings, [x for x in prj.buildings if x.id != b.id]  # the ground without it
        try:
            ground = float(prj.base_ground_z((c.x, c.y)))
            if abs(ground - base_z) < 0.02:
                nb = replace(nb, base_z=ground, roof_z=nb.roof_z + ground - nb.base_z)  # (from just over a ground photo)
                nb = replace(nb, base_z=prj._foot_z(nb.polygon, nb.base_z))
        finally:
            prj.buildings = every
    prj.buildings = [nb if x.id == b.id else x for x in prj.buildings]
    prj._rebuild()
    return nb


# ---------------------------------------------------------------------------------------------- flat faces
def is_drawn_face(m) -> bool:
    return (m is not None and str(m.source).startswith(face_make.SOURCE) and not ln.is_lines(m)
            and face_make.face_of(m) is not None)


def _side_at(ring, p) -> tuple:
    """(the ring's corners, the first and the last number of its sides that are the line at *p*): one side, or the
    whole curve it is part of. The numbers may go past the end (round the ring)."""
    P = np.asarray(ring.coords, float)[:-1, :2]
    n = len(P)
    D = np.roll(P, -1, axis=0) - P
    t = np.clip(((p - P) * D).sum(axis=1) / np.maximum((D ** 2).sum(axis=1), 1e-18), 0.0, 1.0)
    k = int(np.argmin(np.linalg.norm(P + D * t[:, None] - p, axis=1)))
    way = np.arctan2(D[:, 1], D[:, 0])
    bend = np.abs((np.roll(way, -1) - way + math.pi) % (2 * math.pi) - math.pi)  # at the end of each side
    soft = bend < math.radians(CURVE)
    i = j = k
    while j - i < n - 1 and soft[j % n]:
        j += 1
    while j - i < n - 1 and soft[(i - 1) % n]:
        i -= 1
    return P, i, j


def erase_side(prj, mid: int, q, hidden=()) -> dict:
    """The side of the drawn flat face *mid* at *q* erased (one undo step). Shared with another drawn face: the two
    become one. Otherwise the face opens, and its other sides stay as lines. {"what": "joined" | "open" | "gone",
    "models": ids}."""
    from .solid_ops import _OneStep

    m = ln._need_free(prj, [mid])[0]
    plane, poly = face_make.face_of(m)
    p = plane.flat(np.asarray(q, float).reshape(1, 3))[0]
    rings = [poly.exterior, *poly.interiors]
    r = int(np.argmin([ring.distance(Point(p)) for ring in rings]))
    P, i, j = _side_at(rings[r], p)
    n = len(P)
    side = LineString([P[k % n] for k in range(i, j + 2)])
    beside = []
    for x, other, shape in face_make._own_faces(prj, hidden):
        if x.id == m.id or not other.same(plane, plane.world(face_make._corners(poly))):
            continue
        shape = Polygon(plane.flat(other.world(np.asarray(shape.exterior.coords))),
                        [plane.flat(other.world(np.asarray(h.coords))) for h in shape.interiors])
        beside.append((x, shape))
    with _OneStep(prj):
        for x, shape in beside:
            if shape.boundary.distance(Point(p)) > ON or side.intersection(shape.boundary.buffer(ON)).length < 5 * ON:
                continue
            one = _one_face(poly, shape)
            if one is not None:
                prj.remove_items([], [x.id])
                face_make._put(prj, face_make._with_polygon(prj.model(m.id), one))
                prj.mark_changed()
                return {"what": "joined", "models": [m.id]}
        runs = []
        if j - i < n - 1:
            runs.append(LineString([P[k % n] for k in range(j + 1, i + n + 1)]))
        runs += [LineString(ring.coords) for k, ring in enumerate(rings) if k != r]
        if beside:  # sides the next face has too are still drawn by it
            near = shapely.union_all([s.boundary for _x, s in beside]).buffer(ON)
            runs = [c for run in runs for c in shapely.get_parts(run.difference(near)) if c.length > 5 * ON]
        owner = prj.group(prj.owner_of("model", m.id))
        prj.remove_items([], [m.id])
        out = []
        for run in runs:
            c = np.asarray(run.coords)
            closed = len(c) > 3 and float(np.linalg.norm(c[0] - c[-1])) < 1e-9
            made = ln.add_lines(prj, [(plane.world(c[:-1] if closed else c), closed)], layer=m.layer)
            out.append(made.id)
        if owner is not None and out:
            owner = prj.group(owner.id)
            if owner is not None:
                owner.models = list(owner.models) + out
        prj.mark_changed()
    return {"what": "open" if out else "gone", "models": out}


def erase_piece(prj, mid: int, q) -> bool:
    """The straight piece (or the whole curve) of the 3D line *mid* at *q* erased; its other pieces stay (one undo
    step). True when some are left."""
    from .solid_ops import _OneStep

    m, q = ln._need_free(prj, [mid])[0], np.asarray(q, float)
    runs, best = [(np.asarray(P, float), bool(c)) for P, c in ln.runs_of(m)], None
    for r, (P, closed) in enumerate(runs):
        A, B = (P, np.roll(P, -1, axis=0)) if closed else (P[:-1], P[1:])
        D = B - A
        t = np.clip(((q - A) * D).sum(axis=1) / np.maximum((D ** 2).sum(axis=1), 1e-18), 0.0, 1.0)
        off = np.linalg.norm(A + D * t[:, None] - q, axis=1)
        if best is None or off.min() < best[0]:
            best = (float(off.min()), r, int(np.argmin(off)), D)
    _off, r, k, D = best
    P, closed = runs[r]
    W, n = D / np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-12), len(D)
    soft = (W * np.roll(W, -1, axis=0)).sum(axis=1) > math.cos(math.radians(CURVE))  # at the end of each piece
    if not closed:
        soft[-1] = False
    i = j = k
    while j - i < n - 1 and soft[j % n]:
        j += 1
    while j - i < n - 1 and soft[(i - 1) % n]:
        i -= 1
    if not closed:
        rest = [P[:i + 1], P[j + 1:]]
    elif j - i < n - 1:
        rest = [P[[x % n for x in range(j + 1, i + n + 1)]]]
    else:
        rest = []
    left = [run for x, run in enumerate(runs) if x != r] + [(c, False) for c in rest if len(c) > 1]
    with _OneStep(prj):
        if left:
            ln.swap_models(prj, [m.id], [ln.line_parts(left, ln._colour(m))], source=m.source)  # (keeps its pins)
        else:
            prj.remove_items([], [m.id])
        prj.mark_changed()
    return bool(left)


def _one_face(a: Polygon, b: Polygon) -> Polygon | None:
    """Two flat shapes side by side as one; None when they don't make a single one."""
    got = _polygons(shapely.union(a, b, grid_size=face_make.GRID))
    if len(got) != 1:
        got = _polygons(shapely.union(a.buffer(ON, join_style=2), b.buffer(ON, join_style=2)).buffer(-ON, join_style=2))
    if len(got) != 1:
        return None
    one = got[0].simplify(1e-5)  # corners along a straight side that were the other shape's
    return one if isinstance(one, Polygon) and one.is_valid and one.area > 1e-6 else None
