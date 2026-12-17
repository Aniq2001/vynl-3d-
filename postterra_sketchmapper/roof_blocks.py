"""Which block of a building a roof goes on (the Roof tool; video of 17 December: the roof went to the main block when
another block of the same building was clicked).

A building can be many blocks in one: wings pulled out of its walls, towers pulled up from its top. It has one roof
piece, so :func:`put` puts the roof on the block clicked: on that block's own flat top when the building has no roof
yet, and, when another block has the roof already, the clicked block first becomes a building of its own (nothing
looks different), so both have their roofs, each with its own pitch, eaves and Delete."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

from . import roofs
from .solid import FaceError, Solid, _polygons

LEVEL = 0.01  # m: flat tops this close in height are one top
SAME_EAVE = 0.05  # m: a roof this close to a flat top's height stands on it
MIN_TOP = 0.25  # m²: smaller flat bits (sills, caps) take no roof of their own
BESIDE = 0.01  # m: how far out from a block's edge to look at what is next to it


@dataclass(frozen=True)
class Top:
    """One flat top of a building: its outline seen from above (with the towers on it as holes) and its height."""
    outline: Polygon
    z: float


def tops(solid: Solid) -> list:
    """The flat tops of *solid* that are open to the sky, each connected piece on its own."""
    def work():
        normals = solid.normals()
        down = solid._overhangs(normals, float(solid.vertices[:, 2].min()))
        levels: dict = {}
        for f in np.flatnonzero(np.asarray(normals)[:, 2] > 0.999):
            f = int(f)
            if solid._under_cover(f, down):
                continue
            z = float(solid.vertices[solid.faces[f][0], 2].mean())
            key = next((k for k in levels if abs(k - z) < LEVEL), z)
            loops = solid.faces[f]
            levels.setdefault(key, []).append(
                Polygon(solid.vertices[loops[0], :2], [solid.vertices[h, :2] for h in loops[1:]]).buffer(0))
        return tuple(Top(orient(p.simplify(1e-6), 1.0), z) for z, parts in levels.items()
                     for p in _polygons(shapely.union_all(parts), 1e-6) if p.area >= MIN_TOP)

    return list(solid.kept("roof_tops", work))


def top_at(solid: Solid, point, normal) -> Top | None:
    """The flat top of the block clicked at *point*: the top itself, or the one over the wall clicked. None for a
    sloping face or a place with no flat top over it."""
    p, n = np.asarray(point, float)[:3], np.asarray(normal, float)[:3]
    n = n / max(float(np.linalg.norm(n)), 1e-12)
    found = tops(solid)
    if n[2] > 0.999:
        at = shapely.Point(p[0], p[1])
        here = [t for t in found if abs(t.z - p[2]) < SAME_EAVE and t.outline.distance(at) < 1e-3]
        if here:
            return min(here, key=lambda t: abs(t.z - p[2]))
        p = p + (0.0, 0.0, 1e-3)  # a sill or another small bit: the block it is in
        n = np.zeros(3)
    elif abs(n[2]) > 0.3:
        return None
    flat = n[:2] / max(float(np.hypot(n[0], n[1])), 1e-12) if np.hypot(n[0], n[1]) > 1e-9 else np.zeros(2)
    for back in (0.02, 0.5, 1.5):  # just behind the wall; further in for the back of a window pushed in
        at = shapely.Point(*(p[:2] - back * flat))
        over = [t for t in found if t.z > p[2] - LEVEL and t.outline.distance(at) < 1e-3]
        if over:
            return min(over, key=lambda t: t.z)
    return None


def top_of_roof(solid: Solid, piece) -> Top | None:
    """The flat top roof *piece* stands on; None when it stands on none (lifted off, or on sloping walls)."""
    best, most = None, 1e-6
    for t in tops(solid):
        area = _filled(t.outline).intersection(piece.outline).area if abs(t.z - piece.eave) < SAME_EAVE else 0.0
        if area > most:
            best, most = t, area
    return best


def other_block(b, point, normal) -> Top | None:
    """The top clicked at *point* when the roof of building *b* (its piece, or where a new one would go) is on another
    block; None when the click is on the roof's own block, or it can't be told."""
    if b is None or b.solid is None or len(tops(b.solid)) < 2:
        return None
    mine = top_at(b.solid, point, normal)
    if mine is None:
        return None
    if b.roof is not None:
        its = top_of_roof(b.solid, b.roof)
    else:
        F, eave = roofs.walls_top(b.solid, b.polygon, b.roof_z)
        its = next((t for t in tops(b.solid) if abs(t.z - eave) < LEVEL
                    and _filled(t.outline).intersection(F).area > 0.5 * F.area), None)
    return None if its is None or its is mine else mine


def seat(b, top: Top) -> tuple:
    """(outline, eave) for a roof on *top* of building *b*: a tower standing in the middle of it pokes through."""
    F, eave = roofs.walls_top(b.solid, b.polygon, b.roof_z, near=(top.outline, top.z))
    beside = [t.outline for t in tops(b.solid)
              if t is not top and not _filled(top.outline).buffer(1e-6).covers(t.outline)]  # a lower wing cut down
    left = _polygons(F.difference(shapely.union_all(beside)), 1e-6) if beside else []
    return (orient(max(left, key=lambda p: p.area).simplify(1e-6), 1.0) if left else F), eave


def _filled(p: Polygon) -> Polygon:
    return Polygon(p.exterior)


def _foot(solid: Solid, top: Top) -> float:
    """How far down the block under *top* goes: to the roof it stands on (where at least a quarter of its sides come
    down on it), or to the ground."""
    ground = float(solid.vertices[:, 2].min())
    found = tops(solid)
    ring = np.asarray(_filled(top.outline).exterior.coords, float)[:, :2]
    sides: dict = {}
    for a, c in zip(ring[:-1], ring[1:]):
        d = c - a
        length = float(np.hypot(*d))
        if length < 1e-6:
            continue
        at = shapely.Point(*((a + c) / 2 + np.array([d[1], -d[0]]) / length * BESIDE))
        zs = [t.z for t in found if t.outline.distance(at) < 1e-6]
        if any(z > top.z + LEVEL for z in zs):
            continue  # a higher block beside it
        z = max((z for z in zs if z < top.z - LEVEL), default=ground)
        sides[z] = sides.get(z, 0.0) + length
    total = sum(sides.values())
    good = [z for z, length in sides.items() if length >= 0.25 * total]
    return max(good) if good else ground


def _taken_apart(solid: Solid, top: Top) -> tuple:
    """(the block under *top*, the rest) of *solid* as two closed solids."""
    from . import csg
    from .solid_ops import _split_mesh, solid_from_mesh

    ground = float(solid.vertices[:, 2].min())
    low = _foot(solid, top)
    cutter = Solid.from_prism(top.outline, ground - 1.0 if low <= ground + 1e-6 else low, top.z + 1.0)

    def mesh(s):
        V, F, _faces = s.triangles()
        return np.asarray(V, float), np.asarray(F, np.int64), None, np.zeros(len(F), np.int64)

    whole, knife = mesh(solid), mesh(cutter)
    block, rest = csg.csg("intersect", whole, knife), csg.csg("subtract", whole, knife)
    if not len(block[1]) or not len(rest[1]) or len(_split_mesh(block)) != 1:
        raise FaceError("That block can't be taken apart from the others.")
    return solid_from_mesh(block[0], block[1]), solid_from_mesh(rest[0], rest[1])


def _zones_in(solid: Solid, zones) -> tuple:
    """The cuts (windows, doors) of *zones* that are in *solid*'s faces."""
    out = []
    for z in zones or ():
        P = np.asarray(z.outline, float)
        n = np.asarray(z.normal, float)
        for q in (P.mean(axis=0), *(P + 0.02 * (P.mean(axis=0) - P))):
            if any(solid.face_at(p, None, tol=0.02) is not None for p in (q, q + float(z.depth) * n)):
                out.append(z)
                break
    return tuple(out)


def put(prj, bid: int, spec, point, normal, checkpoint: bool = True):
    """Put the roof *spec* on the block of building *bid* clicked at *point* (one undo step). Returns the building that
    has the new roof: a new one when the block had to come apart from the block with the other roof."""
    b0 = prj._roof_target(bid)
    mine = other_block(b0, point, normal)
    if mine is None or (b0.roof is None and prj.lifted(b0) is not b0):
        return prj.set_roof(bid, spec, checkpoint)
    if b0.roof is None:
        piece = roofs.build(spec, *seat(b0, mine))
        prj.last_recut = (0, 0)
        return prj._put_roof(b0, replace(b0, roof=piece), checkpoint)
    return _on_its_own(prj, b0, spec, mine, checkpoint)


def _on_its_own(prj, b0, spec, mine: Top, checkpoint: bool):
    from .project import _with_solid
    from .solid_ops import _rehome

    its = top_of_roof(b0.solid, b0.roof)
    # the block with the old roof stands on the one clicked: that tower comes off, with its roof
    tower = its.z > mine.z and _filled(mine.outline).intersection(its.outline).area > 0.5 * its.outline.area
    block, rest = _taken_apart(b0.solid, its if tower else mine)
    zones = b0.solid.zones
    bare = replace(b0, solid=None, roof=None)
    nb = _with_solid(bare, block.with_zones(_zones_in(block, zones)))
    keep = _with_solid(bare, rest.with_zones(_zones_in(rest, zones)))
    new_id = max(b.id for b in prj.buildings) + 1
    nb = replace(nb, id=new_id, name=f"{b0.name} (block)" if b0.name else "")
    if tower:
        nb = replace(nb, roof=b0.roof)
        keep = replace(keep, roof=roofs.build(replace(spec, locked=False), *seat(keep, mine)))
    else:
        keep = replace(keep, roof=b0.roof)
        nb = replace(nb, roof=roofs.build(replace(spec, locked=False), *roofs.walls_top(block, nb.polygon, nb.roof_z)))

    if checkpoint:
        prj.checkpoint()
    paint = dict(prj.building_face_textures.get(b0.id, {}))
    i = next(k for k, b in enumerate(prj.buildings) if b.id == b0.id)
    prj.buildings = [*prj.buildings[:i], keep, *prj.buildings[i + 1:], nb]
    if b0.id in prj.building_textures:
        prj.building_textures[new_id] = dict(prj.building_textures[b0.id])
    if paint:
        prj._migrate_face_textures(b0, keep, source_textures=paint, target_id=b0.id)
        prj._migrate_face_textures(b0, nb, source_textures=paint, target_id=new_id)
    for g in prj.groups:  # in the same group as the building it came from
        if b0.id in g.buildings:
            g.buildings.append(new_id)
    V, F, _faces = block.triangles()
    _rehome(prj, {b0.id}, set(), ("b", new_id), (V, F))
    prj.last_recut = (0, 0)
    prj._rebuild()
    return prj.building(b0.id if tower else new_id)
