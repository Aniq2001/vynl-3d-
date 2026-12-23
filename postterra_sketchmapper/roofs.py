"""Roofs as pieces of their own: a building's roof sits on its walls like a lid, so it can be picked, changed, swapped
or taken off without touching the walls (their colours, textures, doors, windows and cuts stay).

A roof piece is its settings (RoofSpec), the closed Solid they make and the walls' top it was made on (the outline F
and its height, the eaves). Types (gable, hip, ...) are rebuilt from their settings whenever the walls change; a roof
edited by hand is a "custom" piece and keeps its shape. No Qt here."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace

import numpy as np
import shapely
from shapely.geometry import Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import snap

from .outlines import ROOF, WALL
from .solid import WELD, FaceError, Solid, _polygons

KINDS = ("flat", "shed", "gable", "hip", "pyramid", "mansard", "gambrel", "butterfly", "sawtooth",
         "dutch_gable", "multi_tier")
LABELS = {"flat": "Flat", "shed": "Shed", "gable": "Gable", "hip": "Hip", "pyramid": "Pyramid", "mansard": "Mansard",
          "gambrel": "Gambrel", "butterfly": "Butterfly", "sawtooth": "Saw-tooth", "dutch_gable": "Dutch Gable",
          "multi_tier": "Multi-Tier", "spire": "Spire", "drawn": "Drawn", "custom": "Hand-made"}
DEFAULT_PITCH = {"shed": 10.0, "gable": 30.0, "hip": 25.0, "pyramid": 30.0, "mansard": 20.0, "gambrel": 25.0,
                 "butterfly": 10.0, "sawtooth": 25.0, "dutch_gable": 28.0, "multi_tier": 25.0}
LOWER_PITCH = {"mansard": 70.0, "gambrel": 60.0}  # the steep lower slopes; `pitch` is the low slope on top
THICKNESS = 0.2
OVERHANG = 0.4
FLAT_OVERHANG = 0.3
MULTI_TIER_OVERHANG = 0.6
PARAPET_THICK = 0.2
RIDGE_SNAP = 0.3
RIDGED = ("gable", "hip", "pyramid", "mansard", "gambrel", "butterfly", "dutch_gable")  # kinds whose ridge (or valley) can move across
EDGE_OUT = 0.02  # m: the least a gable end's edge stands out from its wall, so that it can be pulled out again
CUT_LOST = "A shape cut into the roof doesn't fit there any more, so it is gone · Ctrl+Z brings it back"
HAND_MADE = "Hand-made roof · pick a type to start again from settings (your hand edits will go)"


@dataclass(frozen=True)
class RoofSpec:
    """A roof's settings. `rise` is what is kept (the ridge's height over the eaves; a shed's rise across it; how high
    a butterfly's sides rise over its valley; mansard / gambrel: the whole height); `pitch` is how it is typed and
    shown, and a built piece keeps only the rise. None means the default."""
    kind: str
    pitch: float | None = None
    rise: float | None = None
    shift: float = 0.0
    turn: bool = False
    flip: bool = False  # the across axis the other way round (set when the building is turned or mirrored)
    overhang: float | None = None
    thickness: float = THICKNESS
    spacing: float = 5.0
    parapet: float = 0.0
    ridge: tuple = ()
    extra: dict = field(default_factory=dict)
    from_kind: str = ""
    locked: bool = False  # locked to its walls: fitted to them when they change; free (False) stays where it is

    def to_dict(self) -> dict:
        d = asdict(self)
        d["ridge"] = [list(map(float, p)) for p in self.ridge]
        extra = dict(self.extra)
        if "addons" in extra and extra["addons"]:
            extra["addons"] = [dict(a, xy=[float(a["xy"][0]), float(a["xy"][1])]) for a in extra["addons"]]
        d["extra"] = extra
        if not self.locked:  # saved only when locked: a free roof saves as before the lock (old files: free)
            del d["locked"]
        return d

    @classmethod
    def from_dict(cls, d) -> "RoofSpec":
        d = dict(d)
        d["ridge"] = tuple(tuple(float(v) for v in p) for p in d.get("ridge") or ())
        extra = dict(d.get("extra") or {})
        if "addons" in extra and extra["addons"]:
            extra["addons"] = [dict(a, xy=[float(a["xy"][0]), float(a["xy"][1])]) for a in extra["addons"]]
        d["extra"] = extra
        known = cls.__dataclass_fields__
        return cls(**{k: v for k, v in d.items() if k in known})


@dataclass(frozen=True)
class RoofPiece:
    """A roof: its resolved settings, its closed Solid and the walls' top it was built on (outline F, eave z)."""
    spec: RoofSpec
    solid: Solid
    outline: Polygon
    eave: float

    @property
    def parametric(self) -> bool:
        """Made from its settings (it can be rebuilt); False for a roof edited by hand."""
        return self.spec.kind != "custom"

    def kinds(self) -> np.ndarray:
        """WALL or ROOF for each face of the solid (gable triangles and parapets look like the walls)."""
        key = f"roof_kinds:{hash(self.outline.wkb)}:{self.spec.thickness}"
        return self.solid.kept(key, lambda: face_kinds(self.solid, self.outline, self.spec.thickness))

    def top(self) -> float:
        return float(self.solid.vertices[:, 2].max())

    def axes(self):
        """(centre, along, across, half length, half width): the walls' turned rectangle, the ridge running along."""
        return _axes(self.outline, self.spec.turn, self.spec.flip)

    def ridge_line(self):
        """The ridge (or a butterfly's valley, a shed's high edge) on top of the roof as (k, 3) points; None for
        roofs with no ridge."""
        return _ridge_line(self.spec, self.outline, self.eave)

    def pitch_deg(self):
        """The slope in degrees (mansard / gambrel: the low slope on top); None for roofs with no one pitch."""
        return _pitch_of(self.spec, self.outline)

    def eave_edges(self) -> list:
        """[(p, q, out)]: the piece's eaves, its level outer edges at the bottom of the roof (3D end points, and the
        outward direction in plan as a unit 3-vector): what the Roof tool drags out for the overhang."""
        return self.solid.kept("eave_edges", lambda: _eave_edges(self.solid))

    def fits(self, outline: Polygon, eave: float) -> bool:
        """Built on these walls (the same top outline and eaves, within 1 mm)."""
        if abs(float(eave) - self.eave) > 1e-3 or outline is None or outline.is_empty:
            return False
        return shapely.hausdorff_distance(self.outline, outline) <= 1e-3

    def transformed(self, a) -> "RoofPiece":
        """Moved / turned with the building by the 4x4 matrix *a*."""
        a = np.asarray(a, float)
        return self.set_at(orient(shapely.transform(self.outline, lambda xy: xy @ a[:2, :2].T + a[:2, 3]), 1.0), a)

    def set_at(self, outline: Polygon, a) -> "RoofPiece":
        """Moved by the 4x4 matrix *a* onto walls whose top is *outline*."""
        spec = _spec_transformed(self.spec, self.outline, outline, a)
        return RoofPiece(spec, self.solid.transformed(a), outline, float(a[2, 2] * self.eave + a[2, 3]))

    def moved_z(self, dz: float) -> "RoofPiece":
        a = np.eye(4)
        a[2, 3] = float(dz)
        return self.transformed(a)

    def with_solid(self, solid: Solid) -> "RoofPiece":
        """The roof edited by hand into *solid*: a custom piece that remembers what it was made as."""
        if solid.zones is None and self.solid.zones:
            solid = solid.with_zones(self.solid.zones)
        was = self.spec.from_kind if self.spec.kind == "custom" else self.spec.kind
        extra = {k: v for k, v in self.spec.extra.items() if k != "net"}  # (roof_points.py: the roof it was)
        return RoofPiece(replace(self.spec, kind="custom", from_kind=was, extra=extra), solid, self.outline, self.eave)

    def to_dict(self) -> dict:
        return {"spec": self.spec.to_dict(), "solid": self.solid.to_dict(),
                "fit": [shapely.to_wkt(self.outline, rounding_precision=-1), float(self.eave)]}

    @classmethod
    def from_dict(cls, d) -> "RoofPiece":
        wkt, eave = d["fit"]
        return cls(RoofSpec.from_dict(d["spec"]), Solid.from_dict(d["solid"]), shapely.from_wkt(wkt), float(eave))


# =========================================================================== the walls' top
def _eave_edges(solid: Solid) -> tuple:
    """RoofPiece.eave_edges: the level edges of *solid*'s faces that lie on the outer edge of its plan, the lowest
    one where several do (a flat slab's fascia has a top and a bottom edge there)."""
    V = np.asarray(solid.vertices, float)
    tops = []
    for face in solid.faces:
        ring = V[face[0]]
        if len(ring) >= 3 and shapely.Polygon(ring[:, :2]).area > 1e-9:
            tops.append(shapely.Polygon(ring[:, :2]).buffer(1e-7))
    if not tops:
        return ()
    rim = shapely.unary_union(tops).buffer(-1e-7)
    rim = max(rim.geoms, key=lambda g: g.area) if hasattr(rim, "geoms") else rim
    edge_line = rim.exterior
    best = {}
    for face in solid.faces:
        for loop in face:
            for i, j in zip(loop, loop[1:] + loop[:1]):
                p, q = V[i], V[j]
                if abs(p[2] - q[2]) > 1e-9 or np.hypot(*(q[:2] - p[:2])) < 1e-6:
                    continue
                if max(edge_line.distance(shapely.Point(*c[:2])) for c in (p, q, (p + q) / 2)) > 1e-5:
                    continue
                key = tuple(sorted((tuple(np.round(p[:2], 6)), tuple(np.round(q[:2], 6)))))
                if key not in best or p[2] < best[key][0][2] - 1e-9:
                    best[key] = (p, q)
    out = []
    for p, q in best.values():
        d = (q - p)[:2] / np.hypot(*(q - p)[:2])
        n = np.array([d[1], -d[0]])
        mid = (p + q)[:2] / 2
        if rim.contains(shapely.Point(*(mid + 1e-3 * n))):
            n = -n
        out.append((p.copy(), q.copy(), np.array([n[0], n[1], 0.0])))
    return tuple(out)


def walls_top(walls: Solid | None, polygon: Polygon, roof_z: float, near: tuple | None = None) -> tuple:
    """(F, eave): the outline of the walls' top and its height: the walls' up-facing faces at their top height
    (within 1 cm); a plain block (no solid), or a solid with no flat top, gives its polygon at *roof_z*. With *near*
    = (outline, eave) of a roof, the flat top under that roof, not a higher one beside it (a tower, another block)."""
    if walls is None:
        return orient(polygon, 1.0), float(roof_z)
    normals = walls.normals()
    up = [f for f in range(len(walls.faces)) if normals[f][2] > 0.999]
    if not up:
        return orient(polygon, 1.0), float(roof_z)
    zs = {f: float(walls.vertices[walls.faces[f][0], 2].mean()) for f in up}
    top = max(zs.values())
    under = None if near is None or top - min(zs.values()) <= 0.01 else _under(walls, zs, near)
    if under is not None:
        top = under
    parts = [Polygon(walls.vertices[walls.faces[f][0], :2], [walls.vertices[h, :2] for h in walls.faces[f][1:]])
             for f in up if abs(zs[f] - top) < 0.01]
    polys = _polygons(shapely.union_all([p.buffer(0) for p in parts] + _cut_into_top(walls, top)), 1e-6)
    if not polys:
        return orient(polygon, 1.0), float(roof_z)
    F = max(polys, key=lambda p: p.area if under is None else
            (round(p.intersection(near[0]).area, 4), p.area)).simplify(1e-6)
    if F.interiors:  # a parapet's well (a lower roof of the building inside the ring) is covered; a courtyard isn't
        base = float(walls.vertices[:, 2].min())
        lower = [Polygon(walls.vertices[walls.faces[f][0], :2]).buffer(0) for f in up
                 if base + 0.05 < zs[f] <= top - 0.01 or zs[f] >= top + 0.01]  # (higher: a tower, poking through)
        keep = [r for r in F.interiors if not any(Polygon(r).intersection(q).area > 1e-6 for q in lower)]
        F = Polygon(F.exterior, keep)
    return orient(F, 1.0), top


def _under(walls: Solid, zs: dict, near: tuple) -> float | None:
    """The height of the flat faces (*zs*: face -> height) that lie most under the roof outline near[0] (near equals:
    the one closest to its eave near[1]); None when none does."""
    over: dict = {}
    for f, z in zs.items():
        face = walls.faces[f]
        p = Polygon(walls.vertices[face[0], :2], [walls.vertices[h, :2] for h in face[1:]]).buffer(0)
        key = next((k for k in over if abs(k - z) < 0.01), z)
        over[key] = over.get(key, 0.0) + p.intersection(near[0]).area
    most = max(over.values())
    if most < 1e-3:
        return None
    return min((z for z, a in over.items() if a > 0.8 * most), key=lambda z: abs(z - float(near[1])))


def _cut_into_top(walls: Solid, top: float) -> list:
    """Where shapes pushed in with Cut open the walls' top (a hole cut down into it, a wall cut reaching it, the
    walls' part of a window across the eaves): those patches, so the walls' top keeps its outline and the roof on
    it stays as it is."""
    out = []
    for c in walls.zones or ():
        if c.depth >= 0:
            continue
        P = np.asarray(c.outline, float)
        n = np.asarray(c.normal, float)
        if n[2] > 0.9 and abs(P[:, 2].max() - top) < 0.01:  # cut down into the top
            out.append(Polygon(P[:, :2]).buffer(0))
        elif abs(n[2]) < 0.3 and P[:, 2].max() > top - 1e-3:  # a wall cut reaching the top: the strip it opens
            nh = n[:2] / max(float(np.hypot(n[0], n[1])), 1e-12)
            h = np.array([-nh[1], nh[0]])
            o = P[0, :2]
            along = (P[:, :2] - o) @ h
            shape = Polygon(np.column_stack([along, P[:, 2]])).buffer(0)
            strip = shape.intersection(shapely.box(along.min() - 1.0, top - 1e-3, along.max() + 1.0, top + 1.0))
            if strip.is_empty:
                continue
            a, b = o + strip.bounds[0] * h, o + strip.bounds[2] * h
            d = abs(float(c.depth))
            out.append(Polygon([a, b, b - nh * d, a - nh * d]).buffer(0))
    return out


# =========================================================================== building a piece
def build(spec: RoofSpec, outline: Polygon, eave: float) -> RoofPiece:
    """The roof piece *spec* makes on walls whose top is *outline* at *eave* (raises FaceError, with a sentence the
    user can read, when it can't be made there). It is worked out square to the axes (own_frame) and turned back."""
    way = own_frame(outline)
    if way is None or spec.kind == "custom":
        return _made(spec, outline, eave)
    there, back = way
    F = in_own_frame(outline, there)
    piece = _made(_spec_transformed(spec, outline, F, there), F, eave)
    extra = {**piece.spec.extra, **{k: v for k, v in spec.extra.items() if k in ("addons", "ends", "net")}}
    kept = replace(piece.spec, turn=spec.turn, flip=spec.flip, ridge=spec.ridge, extra=extra)
    return RoofPiece(kept, piece.solid.transformed(back), orient(outline, 1.0), float(eave))


def _made(spec: RoofSpec, outline: Polygon, eave: float) -> RoofPiece:
    piece = _built(spec, outline, eave)
    return _with_ends(piece) if spec.extra.get("ends") else piece


def own_frame(outline: Polygon) -> tuple | None:
    """(there, back): the 4x4 that sets walls with the top *outline* with their longest side along an axis and their
    low corner on 0,0 (a side of 6 m is 6 m there, not 5.9999999: a T's arms are as wide as each other), and the one
    that sets them back; None when they stand so. On a turned house, or far from 0,0, rounding puts points a hair
    beside the line they are on: roofs could not be made at some angles, and came out wrong at others."""
    if outline is None or outline.is_empty:
        return None
    P = np.asarray(outline.exterior.coords, float)[:, :2]
    e = np.diff(P, axis=0)
    x, y = e[int(np.argmax(np.hypot(e[:, 0], e[:, 1])))]
    t = math.atan2(y, x)
    t -= round(t / (math.pi / 2)) * (math.pi / 2)
    mid = (P.min(axis=0) + P.max(axis=0)) / 2
    if abs(t) < 1e-9 and np.abs(mid).max() < 1e4:
        return None
    c, s = math.cos(t), math.sin(t)
    there, back = np.eye(4), np.eye(4)
    there[:2, :2], back[:2, :2] = [[c, s], [-s, c]], [[c, -s], [s, c]]
    Q = (P - mid) @ there[:2, :2].T
    low = np.array([v[v < v.min() + 1e-6].mean() for v in Q.T])
    there[:2, 3], back[:2, 3] = -there[:2, :2] @ mid - low, mid + back[:2, :2] @ low
    return there, back


def evened(xy) -> np.ndarray:
    """Points (n, 2) with the coordinates that are equal but for rounding made equal."""
    out = np.array(xy, float).reshape(-1, 2)
    for k in range(2 if len(out) else 0):
        order = np.argsort(out[:, k], kind="stable")
        v = out[order, k]
        start = np.flatnonzero(np.r_[True, np.diff(v) > 1e-6])
        count = np.diff(np.r_[start, len(v)])
        out[order, k] = np.round(np.repeat(np.add.reduceat(v, start) / count, count), 7)
    return out


def in_own_frame(outline: Polygon, there) -> Polygon:
    """*outline* moved by *there* (own_frame)."""
    return orient(shapely.transform(outline, lambda xy: evened(xy @ there[:2, :2].T + there[:2, 3])), 1.0)


# ---- the edge along a gable end (its barge board), pulled out or pushed in on its own with Push/Pull
def is_gable_edge(solid: Solid, f: int) -> bool:
    """Whether face *f* is the upright edge of the slopes at a gable end: a band whose slanting sides run in
    pairs, there and back (an eave's fascia is level; the wall's triangle has no such pairs)."""
    if abs(float(solid.normal(f)[2])) > 1e-3:
        return False
    P = np.asarray(solid.loop_points(f), float)
    e = np.roll(P, -1, axis=0) - P
    flat, up = np.hypot(e[:, 0], e[:, 1]), np.abs(e[:, 2])
    slant = (flat > 0.02) & (up > 0.02 * np.maximum(flat, 1.0))
    if not slant.any():
        return False
    way = e[slant] / np.linalg.norm(e[slant], axis=1)[:, None]
    return bool(((way @ way.T) < -0.9999).any(axis=1).all())


def _gable_edges(solid: Solid, way) -> list:
    """The gable edges that look along the plan direction *way*."""
    way = np.asarray(way, float)[:2]
    return [f for f in range(len(solid.faces))
            if float(solid.normal(f)[:2] @ way) > 0.999 and is_gable_edge(solid, f)]


def with_gable_edge(piece: "RoofPiece", f: int, distance: float) -> "RoofPiece":
    """*piece* with the edge *f* of one gable end pulled out *distance* (in, when negative); its walls, the wall's
    triangle and the other end stay. A roof made from settings stays one: how far each end was pulled is kept in
    ``spec.extra["ends"]`` as [x, y, distance], x and y being the way out in plan."""
    way = np.asarray(piece.solid.normal(f), float)[:2]
    way = way / np.linalg.norm(way)
    distance = float(distance)
    if not piece.parametric or len(_gable_edges(piece.solid, way)) != 1:
        return piece.with_solid(piece.solid.push_pull(f, distance))
    ends = [list(map(float, e)) for e in piece.spec.extra.get("ends") or ()]
    mine = next((e for e in ends if e[0] * way[0] + e[1] * way[1] > 0.999), None)
    if mine is None:
        mine = [float(way[0]), float(way[1]), 0.0]
        ends.append(mine)
    room = float(piece.spec.overhang or 0.0) + mine[2] - EDGE_OUT
    if room > -1e-9 and distance < -room - 1e-9:  # (behind it already: the wall was pulled out past the roof)
        raise FaceError(f"The roof's edge would go behind the wall: it can go in {max(room, 0.0):.2f} m.")
    mine[2] += distance
    spec = replace(piece.spec, extra={**piece.spec.extra, "ends": [e for e in ends if abs(e[2]) > 1e-9]})
    if not spec.extra["ends"]:
        spec.extra.pop("ends")
    return build(spec, piece.outline, piece.eave)


def _with_ends(piece: "RoofPiece") -> "RoofPiece":
    """*piece*, just built, with the ends pulled as its settings say; an end it has no more is left alone."""
    solid, over = piece.solid, float(piece.spec.overhang or 0.0)
    stands = over if over > 0 else EDGE_OUT  # (_built)
    for x, y, d in piece.spec.extra["ends"]:
        edges = _gable_edges(solid, (x, y))
        if len(edges) != 1:
            continue
        out = over + float(d)  # how far the roof's edge stands out from the gable's wall (less than 0: behind it)
        out = EDGE_OUT if abs(out) < EDGE_OUT else out
        if abs(out - stands) > 1e-9:
            solid = solid.push_pull(edges[0], out - stands)
    return replace(piece, solid=solid)


def _end_moved(F: Polygon, way, at, distance: float) -> Polygon:
    """Outline *F* with its one side that looks along *way* and passes *at* moved out *distance*, the sides next to it
    made longer or shorter. Raises FaceError when they do not run straight along *way*."""
    way, at = np.asarray(way, float)[:2], np.asarray(at, float)[:2]
    P = np.asarray(orient(F, 1.0).exterior.coords, float)[:-1, :2]
    on = [i for i in range(len(P)) if abs(float((P[i] - at) @ way)) < 0.01]
    first = [i for i in on if (i - 1) % len(P) not in on]
    if len(on) < 2 or len(first) != 1:
        raise FaceError("That side of the roof is in more than one piece.")
    run = [(first[0] + k) % len(P) for k in range(len(on))]
    before, after = (run[0] - 1) % len(P), (run[-1] + 1) % len(P)
    for i, j in ((before, run[0]), (after, run[-1])):
        e = P[j] - P[i]
        if float(e @ way) < 0.9999 * float(np.hypot(*e)) or float(e @ way) + distance < 0.05:
            raise FaceError("That side of the roof cannot move on its own.")
    P[run] += distance * way
    return orient(Polygon(P, [r.coords for r in F.interiors]), 1.0)


def with_gable_wall(piece: "RoofPiece", f: int, distance: float, zones=None) -> "RoofPiece":
    """*piece* when the gable's wall under its upright face *f* is pushed out *distance* (in, when negative): the
    wall's triangle goes with it, the slopes, the roof's edges and the other end stay where they are. *zones*: the cuts
    to make in it again. A roof made from settings stays one when it can."""
    way = np.asarray(piece.solid.normal(f), float)[:2]
    way = way / np.linalg.norm(way)
    at = np.asarray(piece.solid.loop_points(f), float)[0]
    distance = float(distance)
    F = None
    try:
        F = _end_moved(piece.outline, way, at, distance)
        if not piece.parametric:
            raise FaceError(HAND_MADE)
        ends = [list(map(float, e)) for e in piece.spec.extra.get("ends") or ()]
        mine = next((e for e in ends if e[0] * way[0] + e[1] * way[1] > 0.999), None)
        if mine is None:
            mine = [float(way[0]), float(way[1]), 0.0]
            ends.append(mine)
        mine[2] -= distance
        spec = replace(piece.spec, extra={**piece.spec.extra, "ends": [e for e in ends if abs(e[2]) > 1e-9]})
        if not spec.extra["ends"]:
            spec.extra.pop("ends")
        new = build(oriented_spec(spec, piece.outline, F), F, piece.eave)
        V = np.asarray(piece.solid._strip_collinear().vertices, float)  # its true corners
        stays = V[np.abs((V[:, :2] - at[:2]) @ way) > EDGE_OUT + 1e-3]
        far = np.linalg.norm(stays[:, None, :] - np.asarray(new.solid.vertices, float)[None, :, :], axis=2)
        if not new.solid.is_closed() or (len(stays) and float(far.min(axis=1).max()) > EDGE_OUT + 1e-3):
            raise FaceError("The rest of the roof would move too.")
        if zones:
            from . import wallcut

            new = replace(new, solid=wallcut.recut(new.solid, zones, floor=-math.inf)[0])
        return new
    except (FaceError, ValueError):
        moved = piece.with_solid(piece.solid.push_pull(f, distance))
        return moved if F is None else replace(moved, outline=F)


def _ends_moved(ends, m) -> list:
    """The pulled ends of a roof moved by the 2x2 plan matrix *m*."""
    out = []
    for x, y, d in ends:
        way = np.linalg.inv(m).T @ np.array([x, y], float)  # as a face's normal goes
        size = float(np.linalg.norm(way))
        out.append([float(way[0] / size), float(way[1] / size), float(d) / size])
    return out


def _built(spec: RoofSpec, outline: Polygon, eave: float) -> RoofPiece:
    F = orient(outline, 1.0)
    eave = float(eave)
    if F.is_empty or F.area < 1e-4:
        raise FaceError("The walls have no top to put a roof on.")
    kind = spec.kind
    if kind == "custom":
        raise FaceError(HAND_MADE)
    if kind == "spire":
        piece = _spire(spec, F, eave)
        return apply_addons(piece) if spec.extra.get("addons") else piece
    if kind not in KINDS and kind != "drawn":
        raise FaceError(f"There is no {kind} roof.")
    parapet = max(0.0, float(spec.parapet)) if kind == "flat" else 0.0
    if parapet > 0:
        over = 0.0
    elif spec.overhang is None:
        over = FLAT_OVERHANG if kind == "flat" else MULTI_TIER_OVERHANG if kind == "multi_tier" else OVERHANG
    else:
        over = max(0.0, float(spec.overhang))
    thick = float(spec.thickness)
    if thick <= 0:
        raise FaceError("A roof needs some thickness.")
    O = F if over <= 0 else orient(F.buffer(over, join_style="mitre", mitre_limit=3.0), 1.0)
    if over <= 0:
        for x, y, _d in spec.extra.get("ends") or ():  # an end that does not go with its wall has an edge of its own
            far = max(F.exterior.coords, key=lambda q: q[0] * x + q[1] * y)
            try:
                O = _end_moved(O, (x, y), far, EDGE_OUT)
            except FaceError:
                pass
    if kind == "flat":
        resolved = replace(spec, pitch=None, rise=None, overhang=over, parapet=parapet)
        solid = _flat(F, O, eave, thick, parapet, spec.extra.get("ring", PARAPET_THICK))
        piece = RoofPiece(resolved, solid, F, eave)
        return apply_addons(piece) if spec.extra.get("addons") else piece
    if kind == "drawn":
        facets = drawn_facets(F, eave, spec.ridge)
        rise = max(float(p[2]) for p in spec.ridge) - eave
        resolved = replace(spec, pitch=None, rise=rise, overhang=over)
        facets = _one_facet_a_plane(_carried_out(F, facets, over))
        piece = RoofPiece(resolved, _layered(F, O, eave, thick, facets), F, eave)
        return apply_addons(piece) if spec.extra.get("addons") else piece
    rise = _rise_of(spec, F)
    resolved = replace(spec, pitch=None, rise=rise, overhang=over)
    if kind == "multi_tier":
        solid = build_multi_tier_solid(resolved, F, O, eave, over, thick)
        piece = RoofPiece(resolved, solid, F, eave)
        return apply_addons(piece) if spec.extra.get("addons") else piece
    if kind in LOWER_PITCH:
        resolved = replace(resolved, extra={**spec.extra, "lower": float(spec.extra.get("lower", LOWER_PITCH[kind]))})
    facets = _type_facets(resolved, F, eave, over + 1.0)
    piece = RoofPiece(resolved, _layered(F, O, eave, thick, facets), F, eave)
    return apply_addons(piece) if spec.extra.get("addons") else piece


def _axes(F: Polygon, turn: bool, flip: bool = False):
    from .designs import _rectangle_axes

    c, a, b, L, Wd = _rectangle_axes(F)
    if turn:
        a, b, L, Wd = b, a, Wd, L
    return c, a, (-b if flip else b), L, Wd


def oriented_spec(spec: RoofSpec, F0: Polygon, F1: Polygon) -> RoofSpec:
    """Keep *spec*'s across-axis pointing the same way when the walls' top changes from *F0* to *F1*, so pushing a
    gable end inward past square doesn't rotate the ridge 90 degrees or flip a shed roof backwards."""
    if spec.kind in ("custom", "drawn", "flat", "spire") or F0 is None or F1 is None or F0.is_empty or F1.is_empty:
        return spec
    _c, _a, b0, _L, _W = _axes(F0, spec.turn, spec.flip)
    turn = spec.turn
    _c, a1, b1, _L, _W = _axes(F1, turn)
    if abs(float(b0 @ a1)) > abs(float(b0 @ b1)) + 1e-9:
        turn = not turn
        _c, a1, b1, _L, _W = _axes(F1, turn)
    return replace(spec, turn=turn, flip=bool(float(b0 @ b1) < 0.0))


def _spec_transformed(spec: RoofSpec, F0: Polygon, F1: Polygon, a) -> RoofSpec:
    """*spec* for the roof moved by the 4x4 matrix *a* from walls *F0* to *F1*: its lengths scaled with it, and its
    across axis kept pointing the same way on the building (a shed's high side, a moved ridge, the saw-tooth's
    steps), so that building it again from its settings gives the same roof."""
    m = np.asarray(a, float)[:2, :2]
    sxy, sz = math.sqrt(abs(float(np.linalg.det(m)))), abs(float(a[2, 2]))
    if spec.ridge:
        P = np.asarray(spec.ridge, float) @ np.asarray(a, float)[:3, :3].T + np.asarray(a, float)[:3, 3]
        spec = replace(spec, ridge=tuple(tuple(map(float, p)) for p in P))
    if spec.extra.get("addons"):
        spec = replace(spec, extra={**spec.extra, "addons": transform_addons(spec.extra["addons"], a)})
    if spec.extra.get("ends"):
        spec = replace(spec, extra={**spec.extra, "ends": _ends_moved(spec.extra["ends"], m)})
    if spec.extra.get("net"):  # a roof whose corners were moved by hand (roof_points.py)
        from .roof_points import kept_net

        spec = replace(spec, extra={**spec.extra, "net": kept_net(spec.extra["net"], a)})
    if abs(sxy - 1.0) > 1e-12 or abs(sz - 1.0) > 1e-12:
        sc = lambda v, k: None if v is None else float(v) * k  # noqa: E731
        spec = replace(spec, rise=sc(spec.rise, sz), overhang=sc(spec.overhang, sxy), shift=spec.shift * sxy,
                       spacing=spec.spacing * sxy, thickness=spec.thickness * sz, parapet=spec.parapet * sz)
    if np.allclose(m, np.eye(2)) or spec.kind in ("custom", "drawn") or F0.is_empty or F1.is_empty:
        return spec
    _c, _a, b0, _L, _W = _axes(F0, spec.turn, spec.flip)
    bt = m @ b0
    bt = bt / np.linalg.norm(bt)
    turn = spec.turn
    _c, a1, b1, _L, _W = _axes(F1, turn)
    if abs(float(bt @ a1)) > abs(float(bt @ b1)) + 1e-9:  # the long and short sides changed places
        turn = not turn
        _c, a1, b1, _L, _W = _axes(F1, turn)
    return replace(spec, turn=turn, flip=bool(float(bt @ b1) < 0.0))


def _lower_run(Wd: float) -> float:
    """How far in a mansard / gambrel's steep lower slopes reach."""
    return min(1.2, 0.35 * Wd)


def _run(kind: str, Wd: float, spacing: float) -> float:
    """The run the pitch is measured over: rise = tan(pitch) x run."""
    if kind == "shed":
        return 2 * Wd
    if kind == "sawtooth":
        return 2 * Wd / _bays(Wd, spacing)
    return Wd


def _bays(Wd: float, spacing: float) -> int:
    return max(1, int(round(2 * Wd / max(0.5, float(spacing)))))


def _rise_of(spec: RoofSpec, F: Polygon) -> float:
    """The rise from the spec: its rise if it has one, else from its pitch (or the kind's default pitch)."""
    _c, _a, _b, _L, Wd = _axes(F, spec.turn, spec.flip)
    if spec.rise is not None:
        rise = float(spec.rise)
        if spec.kind in LOWER_PITCH:
            d = _lower_run(Wd)
            lower = math.tan(math.radians(spec.extra.get("lower", LOWER_PITCH[spec.kind])))
            if rise - d * lower <= 1e-3:
                raise FaceError("That ridge is too low for this roof's steep lower slopes.")
        elif rise <= 1e-3:
            raise FaceError("A sloping roof needs its ridge above the eaves: pick Flat for a flat roof.")
        return rise
    pitch = float(spec.pitch if spec.pitch is not None else DEFAULT_PITCH[spec.kind])
    if not 0.0 < pitch < 89.0:
        raise FaceError("The pitch has to be between 0° and 89°.")
    t = math.tan(math.radians(pitch))
    if spec.kind in LOWER_PITCH:
        d = _lower_run(Wd)
        lower = math.tan(math.radians(spec.extra.get("lower", LOWER_PITCH[spec.kind])))
        return d * lower + (Wd - d) * t
    return t * _run(spec.kind, Wd, spec.spacing)


def _pitch_of(spec: RoofSpec, F: Polygon):
    if spec.kind not in KINDS or spec.kind == "flat" or spec.rise is None:
        return None
    _c, _a, _b, _L, Wd = _axes(F, spec.turn, spec.flip)
    if spec.kind in LOWER_PITCH:
        d = _lower_run(Wd)
        lower = math.tan(math.radians(spec.extra.get("lower", LOWER_PITCH[spec.kind])))
        return math.degrees(math.atan((spec.rise - d * lower) / (Wd - d)))
    return math.degrees(math.atan(spec.rise / _run(spec.kind, Wd, spec.spacing)))


def _ext(frm, to, far):
    """A point *far* beyond *to* on the line from *frm* through *to* (a hip line carried out past the walls)."""
    d = np.subtract(to, frm)
    n = float(np.hypot(*d))
    return tuple(np.add(to, d / n * far)) if n > 1e-9 else tuple(to)


def _poly(pts):
    out = []
    for p in pts:
        if not out or np.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) > 1e-9:
            out.append(p)
    if len(out) > 1 and np.hypot(out[0][0] - out[-1][0], out[0][1] - out[-1][1]) <= 1e-9:
        out.pop()
    return out


def _type_facets(spec: RoofSpec, F: Polygon, eave: float, grow: float) -> list:
    """[(2D polygon, (a, b, c))]: the underside planes of a roof type, each through the wall line at the eaves,
    reaching *grow* past the walls (clipped later)."""
    from .designs import _plane_through

    c, a, b, L, Wd = _axes(F, spec.turn, spec.flip)
    kind, rise, s = spec.kind, float(spec.rise), float(spec.shift) if spec.kind in RIDGED else 0.0
    L2, W2 = L + grow, Wd + grow
    far = 4.0 * (grow + L + Wd)

    def P(*pts):
        return Polygon([tuple(c + x * a + y * b) for x, y in _poly(pts)])

    def pl(pt, inward, slope, z0):
        return _plane_through(c + pt[0] * a + pt[1] * b, inward[0] * a + inward[1] * b, slope, z0)

    def hip(Lh, Wh, z0, up, s, outer):
        """A hip over the rectangle +-Lh x +-Wh from *z0* rising *up* to a ridge across at *s*; *outer*: its pieces
        reach out past the rectangle (else they stop at it)."""
        r = max(0.0, Lh - Wh)
        R1, R2 = (-r, s), (r, s)
        NE, NW, SE, SW = (Lh, Wh), (-Lh, Wh), (Lh, -Wh), (-Lh, -Wh)
        o = (lambda R, C: _ext(R, C, far)) if outer else (lambda R, C: C)
        se = up / (Lh - r)
        return [(P(o(R1, NW), R1, R2, o(R2, NE)), pl((0, Wh), (0, -1), up / (Wh - s), z0)),
                (P(o(R2, SE), R2, R1, o(R1, SW)), pl((0, -Wh), (0, 1), up / (Wh + s), z0)),
                (P(o(R2, NE), R2, o(R2, SE)), pl((Lh, 0), (-1, 0), se, z0)),
                (P(o(R1, SW), R1, o(R1, NW)), pl((-Lh, 0), (1, 0), se, z0))]

    def gable(Wh, y_out, z0, up, s):
        """Two slopes from the lines y = +-Wh at *z0* up *up* to a ridge at *s*; pieces reach out to +-y_out."""
        return [(P((-L2, s), (L2, s), (L2, y_out), (-L2, y_out)), pl((0, Wh), (0, -1), up / (Wh - s), z0)),
                (P((-L2, -y_out), (L2, -y_out), (L2, s), (-L2, s)), pl((0, -Wh), (0, 1), up / (Wh + s), z0))]

    if kind in RIDGED:
        room = Wd - (_lower_run(Wd) if kind in LOWER_PITCH else 0.0)
        if abs(s) >= room - 0.1:
            raise FaceError("The ridge can't go past the walls.")
    if kind == "shed":
        return [(P((-L2, -W2), (L2, -W2), (L2, W2), (-L2, W2)), pl((0, -Wd), (0, 1), rise / (2 * Wd), eave))]
    if kind == "gable":
        return gable(Wd, W2, eave, rise, s)
    if kind == "hip":
        if abs(s) < 1e-6 and is_complex_footprint(F):
            try:
                pitch_deg = math.degrees(math.atan(rise / max(Wd, 1e-6)))
                return straight_skeleton_facets(F, eave, pitch_deg, grow)
            except (FaceError, ValueError):
                pass
        return hip(L, Wd, eave, rise, s, True)
    if kind == "dutch_gable":
        return dutch_gable_facets(spec, F, eave, grow)
    if kind == "pyramid":
        A = (0.0, s)
        NE, NW, SE, SW = (L, Wd), (-L, Wd), (L, -Wd), (-L, -Wd)
        e = lambda C: _ext(A, C, far)  # noqa: E731
        return [(P(e(NW), A, e(NE)), pl((0, Wd), (0, -1), rise / (Wd - s), eave)),
                (P(e(SE), A, e(SW)), pl((0, -Wd), (0, 1), rise / (Wd + s), eave)),
                (P(e(NE), A, e(SE)), pl((L, 0), (-1, 0), rise / L, eave)),
                (P(e(SW), A, e(NW)), pl((-L, 0), (1, 0), rise / L, eave))]
    if kind in LOWER_PITCH:
        d = _lower_run(Wd)
        tl = math.tan(math.radians(spec.extra["lower"]))
        eave2, up = eave + tl * d, rise - tl * d
        Li, Wi = L - d, Wd - d
        if kind == "gambrel":
            return [(P((-L2, Wi), (L2, Wi), (L2, W2), (-L2, W2)), pl((0, Wd), (0, -1), tl, eave)),
                    (P((-L2, -W2), (L2, -W2), (L2, -Wi), (-L2, -Wi)), pl((0, -Wd), (0, 1), tl, eave))] + \
                gable(Wi, Wi, eave2, up, s)
        BNE, BNW, BSE, BSW = (Li, Wi), (-Li, Wi), (Li, -Wi), (-Li, -Wi)
        NE, NW, SE, SW = (L, Wd), (-L, Wd), (L, -Wd), (-L, -Wd)
        e = lambda B, C: _ext(B, C, far)  # noqa: E731
        lower = [(P(e(BNW, NW), BNW, BNE, e(BNE, NE)), pl((0, Wd), (0, -1), tl, eave)),
                 (P(e(BSE, SE), BSE, BSW, e(BSW, SW)), pl((0, -Wd), (0, 1), tl, eave)),
                 (P(e(BNE, NE), BNE, BSE, e(BSE, SE)), pl((L, 0), (-1, 0), tl, eave)),
                 (P(e(BSW, SW), BSW, BNW, e(BNW, NW)), pl((-L, 0), (1, 0), tl, eave))]
        return lower + hip(Li, Wi, eave2, up, s, False)
    if kind == "butterfly":  # sides rise from a valley at the eaves
        return [(P((-L2, s), (L2, s), (L2, W2), (-L2, W2)), pl((0, s), (0, 1), rise / (Wd - s), eave)),
                (P((-L2, -W2), (L2, -W2), (L2, s), (-L2, s)), pl((0, s), (0, -1), rise / (Wd + s), eave))]
    if kind == "sawtooth":  # bays across, each rising to a step (where the glass goes)
        n = _bays(Wd, spec.spacing)
        bay = 2 * Wd / n
        ys = [-Wd + bay * k for k in range(n + 1)]
        out = []
        for k in range(n):
            y0 = -W2 if k == 0 else ys[k]
            y1 = W2 if k == n - 1 else ys[k + 1]
            out.append((P((-L2, y0), (L2, y0), (L2, y1), (-L2, y1)), pl((0, ys[k]), (0, 1), rise / bay, eave)))
        return out
    raise FaceError(f"There is no {kind} roof.")


def _layered(F: Polygon, O: Polygon, eave: float, thick: float, facets) -> Solid:
    """The roof slab over O: its underside on the *facets*' planes, sitting on the walls' top F at the eaves; the
    top is the underside raised by the slab's *thick*ness measured square to each slope."""
    top, bottom = [], [(F, (0.0, 0.0, eave))]
    strip = O.difference(F) if O is not F else None
    for p, (a, b, cc) in facets:
        part = p.intersection(O)
        if part.area > 1e-8:
            top.append((part, (a, b, cc + thick * math.sqrt(1.0 + a * a + b * b))))
        if strip is not None and not strip.is_empty:
            under = p.intersection(strip)
            if under.area > 1e-8:
                bottom.append((under, (a, b, cc)))
    return Solid.from_layers(O, top, bottom)


def _flat(F: Polygon, O: Polygon, eave: float, thick: float, parapet: float, ring_w: float) -> Solid:
    if parapet <= 0:
        return Solid.from_layers(O, [(O, (0.0, 0.0, eave + thick))], [(O, (0.0, 0.0, eave))])
    inner = F.buffer(-ring_w, join_style="mitre", mitre_limit=3.0)
    if inner.is_empty or inner.area < 1e-4:
        raise FaceError("The building is too small for a parapet that thick.")
    ring = F.difference(inner)
    return Solid.from_layers(F, [(ring, (0.0, 0.0, eave + thick + parapet)), (inner, (0.0, 0.0, eave + thick))],
                             [(F, (0.0, 0.0, eave))])


def _spire(spec: RoofSpec, F: Polygon, eave: float) -> RoofPiece:
    from .design_gothic import spire_roof_facets

    vals = {"sides": 8, "height": 10.0, **spec.extra}
    try:
        solid = Solid.from_facets(F, eave, spire_roof_facets(F, vals, eave))
    except ValueError as e:
        raise FaceError(str(e)) from e
    if not solid.is_closed():
        raise FaceError("That spire roof didn't come out whole on this building: try another number of sides.")
    resolved = replace(spec, pitch=None, rise=float(vals["height"]), overhang=0.0, extra=vals)
    return RoofPiece(resolved, solid, F, eave)


# =========================================================================== Draw
_DRAW_REFUSED = "Draw the ridge inside the walls, without crossing itself."


def snap_ridge_point(outline: Polygon, xy, tol: float = RIDGE_SNAP) -> np.ndarray:
    """*xy* moved onto the nearest wall line when it is within *tol* of it (a gable end goes there)."""
    p = Point(float(xy[0]), float(xy[1]))
    edge = outline.boundary
    if edge.distance(p) <= tol:
        q = edge.interpolate(edge.project(p))
        return np.array([q.x, q.y])
    return np.array([p.x, p.y])


def drawn_facets(outline: Polygon, eave: float, ridge) -> list:
    """[(2D triangle, (a, b, c))]: the underside of a roof drawn by hand, from its *ridge* points (x, y, z) over the
    walls' top *outline* at *eave*. Every outline corner joins its nearest ridge point; the pieces between two
    neighbouring joins, the wall between them and the ridge between them slope from the eaves up to the ridge (a ridge
    point on a wall makes a gable end there). Raises FaceError when the ridge leaves the walls or crosses itself."""
    from shapely.geometry import LineString

    F = orient(outline, 1.0)
    R = [np.array([float(p[0]), float(p[1])]) for p in ridge]
    Rz = [float(p[2]) for p in ridge]
    if not R or any(z <= eave + 1e-3 for z in Rz):
        raise FaceError(_DRAW_REFUSED if R else "Draw the ridge first.")
    inside = F.buffer(1e-6)
    path = LineString(R) if len(R) > 1 else Point(R[0])
    if not inside.covers(path) or (len(R) > 1 and (not path.is_simple or path.length < 1e-6)):
        raise FaceError(_DRAW_REFUSED)
    if any(np.hypot(*(R[i] - R[i + 1])) < 1e-6 for i in range(len(R) - 1)):
        raise FaceError(_DRAW_REFUSED)

    def key(xy):
        return (round(float(xy[0]), 7), round(float(xy[1]), 7))

    height = {key(p): z for p, z in zip(R, Rz)}
    on_wall = [i for i, p in enumerate(R) if F.boundary.distance(Point(*p)) < 1e-6]
    regions = []
    for ring in [F.exterior, *F.interiors]:
        pts = [np.array(p) for p in np.asarray(ring.coords)[:-1, :2]]
        for i in on_wall:  # ridge points on this wall line split it
            for k in range(len(pts)):
                a, b = pts[k], pts[(k + 1) % len(pts)]
                seg = LineString([a, b])
                if seg.distance(Point(*R[i])) < 1e-6 and np.hypot(*(R[i] - a)) > 1e-6 and np.hypot(*(R[i] - b)) > 1e-6:
                    pts.insert(k + 1, R[i].copy())
                    break
        near = []
        for p in pts:
            d = [np.hypot(*(p - r)) for r in R]
            near.append(int(np.argmin(d)))
        for k in range(len(pts)):
            j = (k + 1) % len(pts)
            ti, tj = near[k], near[j]
            step = 1 if ti >= tj else -1
            loop = _poly([tuple(p) for p in [pts[k], pts[j]] + [R[m] for m in range(tj, ti + step, step)]])
            if len(loop) < 3:  # a wall line up to a ridge point on it: nothing in between
                continue
            poly = Polygon(loop)
            if poly.area < 1e-8:
                continue
            if not poly.is_valid or not inside.covers(poly):
                raise FaceError(_DRAW_REFUSED)
            regions.append(poly)
    for i in range(len(regions)):
        for j in range(i + 1, len(regions)):
            if regions[i].intersection(regions[j]).area > 1e-6:
                raise FaceError(_DRAW_REFUSED)
    if abs(sum(r.area for r in regions) - F.area) > 1e-6 * max(1.0, F.area):
        raise FaceError(_DRAW_REFUSED)
    out = []
    for poly in regions:
        for tri in shapely.get_parts(shapely.constrained_delaunay_triangles(poly)):
            xy = np.asarray(tri.exterior.coords)[:3, :2]
            z = [height.get(key(p), eave) for p in xy]
            A = np.column_stack([xy, np.ones(3)])
            if abs(np.linalg.det(A)) < 1e-12:
                continue
            out.append((orient(tri, 1.0), tuple(float(v) for v in np.linalg.solve(A, z))))
    return out


def _one_facet_a_plane(facets) -> list:
    """*facets* with those on one plane joined (a drawn slope comes as two triangles where its ends differ): the
    slab's top is then one face a slope, as for the typed kinds, not two that miss each other by a hair."""
    groups = []  # [(a, b, c), [polygons]]
    for poly, abc in facets:
        abc = tuple(float(v) for v in abc)
        for g in groups:
            if max(abs(x - y) for x, y in zip(g[0], abc)) < 1e-7:
                g[1].append(poly)
                break
        else:
            groups.append((abc, [poly]))
    out = []
    for abc, polys in groups:
        joined = shapely.union_all(polys) if len(polys) > 1 else polys[0]
        for part in getattr(joined, "geoms", [joined]):
            if isinstance(part, Polygon) and part.area > 1e-9:
                out.append((orient(part, 1.0), abc))
    return out


def _carried_out(F: Polygon, facets, over: float) -> list:
    """*facets* inside the walls' top with the overhang added: past each wall line the facet on that line goes on
    out (the same plane, so the eaves and the rakes keep their slope)."""
    if over <= 0:
        return facets
    from shapely.geometry import LineString

    reach = 1.5 * over
    extra = [[] for _ in facets]
    corners = np.unique(np.round(np.vstack([np.asarray(f.exterior.coords)[:-1, :2] for f, _ in facets]), 9), axis=0)
    for ring in [F.exterior, *F.interiors]:
        ring_pts = np.asarray(ring.coords)[:-1, :2]
        pts = []  # the ring with the facets' corners on it put in (a gable end splits its wall line)
        for k in range(len(ring_pts)):
            p, q = ring_pts[k], ring_pts[(k + 1) % len(ring_pts)]
            d = q - p
            t = ((corners - p) @ d) / float(d @ d)
            off = np.abs((corners[:, 0] - p[0]) * d[1] - (corners[:, 1] - p[1]) * d[0]) / np.hypot(*d)
            mid = sorted(float(s) for s in t[(off < 1e-6) & (t > 1e-9) & (t < 1 - 1e-9)])
            pts.append(p)
            pts.extend(p + s * d for s in mid)
        pts = np.asarray(pts)
        n = len(pts)
        e = np.roll(pts, -1, axis=0) - pts
        out_n = np.column_stack([e[:, 1], -e[:, 0]]) / np.hypot(e[:, 0], e[:, 1])[:, None]  # the inside is left
        miter = []
        for k in range(n):
            a, b = out_n[k - 1], out_n[k]
            m = (a + b) / max(1e-9, 1.0 + float(a @ b))
            ln = float(np.hypot(*m))
            miter.append(m * min(1.0, 3.0 / ln) if ln > 0 else b)
        for k in range(n):
            p, q = pts[k], pts[(k + 1) % n]
            pe, qe = p + miter[k] * reach, q + miter[(k + 1) % n] * reach
            cross = LineString([p, pe]).intersection(LineString([q, qe]))
            if not cross.is_empty and cross.geom_type == "Point":
                quad = Polygon([p, q, (cross.x, cross.y)])
            else:
                quad = Polygon([p, q, qe, pe])
            if not quad.is_valid or quad.area < 1e-10:
                continue
            mid = Point(*((p + q) / 2))
            seg = LineString([p, q])
            shared = [f.boundary.intersection(seg).length if f.distance(mid) < 1e-6 else 0.0 for f, _ in facets]
            i = int(np.argmax(shared)) if max(shared) > 0 else int(np.argmin([f.distance(mid) for f, _ in facets]))
            extra[i].append(quad)
    return [(shapely.union_all([f, *more]) if more else f, abc) for (f, abc), more in zip(facets, extra)]


def _ridge_line(spec: RoofSpec, F: Polygon, eave: float):
    kind = spec.kind
    if kind == "drawn":
        return np.array([(float(x), float(y), float(z) + float(spec.thickness)) for x, y, z in spec.ridge])
    if kind not in RIDGED and kind not in ("shed", "multi_tier") or spec.rise is None:
        return None
    c, a, b, L, Wd = _axes(F, spec.turn, spec.flip)
    s, rise, t = float(spec.shift), float(spec.rise), float(spec.thickness)

    def at(pts, z, slopes):
        z = z + t * math.sqrt(1.0 + max(slopes) ** 2)
        return np.array([(*(c + x * a + y * b), z) for x, y in pts])

    if kind == "shed":
        return at([(-L, Wd), (L, Wd)], eave + rise, [rise / (2 * Wd)])
    if kind == "butterfly":
        return at([(-L, s), (L, s)], eave, [rise / (Wd - s), rise / (Wd + s)])
    if kind == "pyramid":
        return at([(0.0, s)], eave + rise, [rise / (Wd - s), rise / (Wd + s), rise / L])
    if kind == "gable":
        return at([(-L, s), (L, s)], eave + rise, [rise / (Wd - s), rise / (Wd + s)])
    if kind == "gambrel":
        d = _lower_run(Wd)
        up = rise - math.tan(math.radians(spec.extra.get("lower", LOWER_PITCH[kind]))) * d
        return at([(-L, s), (L, s)], eave + rise, [up / (Wd - d - s), up / (Wd - d + s)])
    if kind == "dutch_gable":
        frac = float(np.clip(spec.extra.get("break", 0.65), 0.25, 0.85))
        d = min(frac * Wd, L - 0.15)
        Li = max(0.0, L - d)
        return at([(-Li, s), (Li, s)], eave + rise, [rise / (Wd - s), rise / (Wd + s)])
    if kind == "multi_tier":
        slope = rise / max(Wd, 1e-6)
        lower_frac = float(np.clip(spec.extra.get("lower_frac", 0.42), 0.2, 0.6))
        band_frac = float(np.clip(spec.extra.get("band_frac", 0.24), 0.12, 0.4))
        d1 = min(lower_frac * Wd, L - 0.35, Wd - 0.35)
        Li, Wi = max(0.1, L - d1), max(0.1, Wd - d1)
        band_h = max(0.55 if rise >= 1.2 else 0.25 * rise, band_frac * rise)
        z_top = eave + slope * d1 + t * math.sqrt(1.0 + slope * slope) + band_h + slope * Wi
        r = max(0.0, Li - Wi)
        return at([(-r, 0.0), (r, 0.0)], z_top, [slope])
    Lh, Wh, up = L, Wd, rise
    if kind == "mansard":
        d = _lower_run(Wd)
        Lh, Wh, up = L - d, Wd - d, rise - math.tan(math.radians(spec.extra.get("lower", LOWER_PITCH[kind]))) * d
    r = max(0.0, Lh - Wh)
    return at([(-r, s), (r, s)], eave + rise, [up / (Wh - s), up / (Wh + s), up / (Lh - r)])


# =========================================================================== lifting an old roof off, joining one back
LIFT_REFUSED = ("This building has walls above its lowest roof, so the roof tools can't lift that roof off. Use "
                "Push/Pull and Line on it, or pick a roof type to put a new roof on its top.")


def split_at(solid: Solid) -> tuple:
    """(walls, roof or None, z): an old building whose roof is part of its walls, split where its lowest sloping
    roof starts. A building with no sloping roof stays whole (walls = *solid*, roof None, z its top). Raises
    FaceError(LIFT_REFUSED) when walls stand above the lowest roof (a lower wing next to a taller block)."""
    from .solid import _pairs

    normals = solid.normals()
    roof = solid.roof_faces()
    V = solid.vertices
    # truly sloping: not level, and not upright (a Cut hole in a flat top has upright sides in the roof's colour)
    sloping = [f for f in range(len(solid.faces)) if roof[f] and 0.05 < normals[f][2] < 0.999]
    if sloping:  # and open to the sky: the floor of a round window or a traced ornament is under its wall
        down = solid._overhangs(normals, float(solid.vertices[:, 2].min()))
        sloping = [f for f in sloping if not solid._under_cover(f, down)]
    if not sloping:
        return solid, None, float(V[:, 2].max())
    feet = {f: float(V[solid.faces[f][0], 2].min()) for f in sloping}
    z = min(feet.values())
    edge_faces = solid._edge_faces()
    for f in sloping:  # a higher roof standing on a wall: walls above the lowest roof
        if feet[f] <= z + 1e-3:
            continue
        for a, b in _pairs(solid.faces[f][0]):
            if abs(V[a, 2] - feet[f]) > 1e-4 or abs(V[b, 2] - feet[f]) > 1e-4:
                continue
            for g in edge_faces.get((min(a, b), max(a, b)), []):
                if g != f and abs(normals[g][2]) < 0.1 and V[solid.faces[g][0], 2].min() < feet[f] - 1e-3:
                    raise FaceError(LIFT_REFUSED)
    try:
        cut = solid.cut_walls(z)
    except FaceError:  # no wall crosses the eaves (a hip on a box): nothing to cut
        cut = solid
    below, above = [], []
    for f, face in enumerate(cut.faces):
        zs = cut.vertices[face[0], 2]
        if zs.max() <= z + 1e-6:
            below.append(f)
        elif zs.min() >= z - 1e-6:
            above.append(f)
        else:
            raise FaceError(LIFT_REFUSED)
    zones = solid.zones
    wall_zones = None if zones is None else tuple(c for c in zones if c.outline[:, 2].min() < z - 1e-6)
    roof_zones = None if zones is None else tuple(c for c in zones if c.outline[:, 2].max() > z + 1e-6)
    walls = _capped(cut, below, True)
    lid = _capped(cut, above, False)
    if not (walls.is_closed() and lid.is_closed()) or walls.volume() <= 0 or lid.volume() <= 0:
        raise FaceError(LIFT_REFUSED)
    if wall_zones is not None:
        walls, lid = walls.with_zones(wall_zones), lid.with_zones(roof_zones)
    return walls, lid, z


def _capped(solid: Solid, part, up: bool) -> Solid:
    """The faces *part* of *solid* closed by a level face over their open edges (looking up for the walls, down for
    the roof)."""
    from .solid import _pairs

    V = solid.vertices

    def key(i):
        return tuple(np.round(V[i], 6))

    directed = {}
    for f in part:
        for loop in solid.faces[f]:
            for a, b in _pairs(loop):
                directed[(key(a), key(b))] = (a, b)
    nxt = {}
    for (ka, kb), (a, b) in directed.items():
        if (kb, ka) not in directed:
            nxt.setdefault(kb, []).append(ka)  # the cap runs the open edge the other way
    loops = []
    while nxt:
        start = next(iter(nxt))
        loop, here = [start], start
        while True:
            options = nxt.get(here)
            if not options:
                break
            there = options.pop()
            if not options:
                del nxt[here]
            if there == start:
                break
            loop.append(there)
            here = there
        if len(loop) >= 3:
            loops.append(np.array(loop, float))
    outers, holes = [], []
    for loop in loops:
        x, y = loop[:, 0], loop[:, 1]
        area = 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))
        (outers if (area > 0) == up else holes).append(loop)
    caps = [[o] for o in outers]
    for h in holes:
        p = Point(*h[0, :2])
        owner = next((c for c in caps if Polygon(c[0][:, :2]).buffer(1e-7).contains(p)), None)
        if owner is not None:
            owner.append(h)
    verts = [V]
    faces = [solid.faces[f] for f in part]
    n = len(V)
    for cap in caps:
        face = []
        for loop in cap:
            verts.append(loop)
            face.append(list(range(n, n + len(loop))))
            n += len(loop)
        faces.append(face)
    return Solid._cleaned(np.vstack(verts), faces, drop_degenerate=True)


def _seam_pairs(s: Solid, walls: Solid, roof: Solid) -> set:
    """The 1-to-1 coplanar face pairs (min(f, g), max(f, g)) across the seam between *walls* and *roof* (a gable
    triangle over an undivided wall): only those pairs join into one face. A shape or line drawn on a wall or on the
    roof stays its own face even when it touches the eaves (splitting one side into multiple faces meeting the same
    neighbour across the seam) (owner, 14 Dec: "After applying roof model, cannot draw shape on the sides anymore")."""
    N = s.normals()
    cos = math.cos(math.radians(0.5))
    origin = {}

    def piece(f):
        if f not in origin:
            poly, o, u, v = s.polygon2d(f)
            q = poly.representative_point()
            p = o + q.x * u + q.y * v
            origin[f] = (0 if walls.face_at(p, N[f], tol=1e-4) is not None else
                         1 if roof.face_at(p, N[f], tol=1e-4) is not None else 2)
        return origin[f]

    partners = {}
    for fs in s._edge_faces().values():
        if len(fs) != 2 or fs[0] == fs[1]:
            continue
        f, g = fs
        if N[f] @ N[g] < cos or abs(float(N[f] @ (s.vertices[s.faces[f][0][0]] - s.vertices[s.faces[g][0][0]]))) >= 1e-3:
            continue
        pf, pg = piece(f), piece(g)
        if pf in (0, 1) and pg in (0, 1) and pf != pg:
            partners.setdefault(f, set()).add(g)
            partners.setdefault(g, set()).add(f)
    return {(min(f, g), max(f, g))
            for f, gs in partners.items() if len(gs) == 1
            for g in gs if len(partners[g]) == 1}


def joined(walls: Solid, roof: Solid) -> Solid:
    """Walls and a roof piece as one closed building: the walls' top and the roof's seat over it go, the rest is
    welded. Falls back to both shells in one Solid when they don't meet cleanly."""
    zones = None if walls.zones is None and roof.zones is None else (walls.zones or ()) + (roof.zones or ())
    wn, rn = walls.normals(), roof.normals()
    seats = [f for f in range(len(roof.faces)) if rn[f][2] < -0.999]
    two_shells = Solid(np.vstack([walls.vertices, roof.vertices]),
                       walls.faces + [[[i + len(walls.vertices) for i in loop] for loop in face] for face in roof.faces],
                       zones)
    if not seats:
        return two_shells
    z = min(float(roof.vertices[roof.faces[f][0], 2].mean()) for f in seats)

    def level(s, normals, sign):
        out = []
        for f in range(len(s.faces)):
            if sign * normals[f][2] > 0.999 and np.all(np.abs(s.vertices[s.faces[f][0], 2] - z) < 1e-4):
                out.append(f)
        return out

    def area(s, faces):
        return shapely.union_all([Polygon(s.vertices[s.faces[f][0], :2],
                                          [s.vertices[h, :2] for h in s.faces[f][1:]]).buffer(0) for f in faces])

    top, seat = level(walls, wn, 1), level(roof, rn, -1)
    if not top or not seat:
        return two_shells
    A, B = area(walls, top), area(roof, seat)
    B = snap(B, A, WELD).buffer(0)
    verts = [walls.vertices, roof.vertices]
    n0 = len(walls.vertices)
    n = n0 + len(roof.vertices)
    faces = [walls.faces[f] for f in range(len(walls.faces)) if f not in set(top)]
    faces += [[[i + n0 for i in loop] for loop in roof.faces[f]] for f in range(len(roof.faces)) if f not in set(seat)]
    for geom, up in ((A.difference(B), True), (B.difference(A), False)):
        for part in _polygons(geom, 1e-8):
            if part.buffer(-WELD).is_empty:
                continue
            part = orient(part, 1.0)
            face = []
            for ring in [part.exterior, *part.interiors]:
                xy = np.asarray(ring.coords)[:-1, :2]
                if not up:
                    xy = xy[::-1]
                verts.append(np.column_stack([xy, np.full(len(xy), z)]))
                face.append(list(range(n, n + len(xy))))
                n += len(xy)
            faces.append(face)
    out = Solid._cleaned(np.vstack(verts), faces, drop_degenerate=True)
    out = out.merged_coplanar(pairs=_seam_pairs(out, walls, roof))
    if not out.is_closed() or abs(out.volume() - walls.volume() - roof.volume()) > 1e-6 * max(1.0, out.volume()):
        return two_shells
    return out if zones is None else out.with_zones(zones)


def whole(b) -> Solid:
    """Building *b*'s walls and roof piece as one solid (to find faces on, draw outlines of, share or export); without
    a roof piece, its walls."""
    walls = b.solid if b.solid is not None else None
    roof = getattr(b, "roof", None)
    if roof is None:
        return walls if walls is not None else Solid.from_prism(b.polygon, b.base_z, b.roof_z)
    holder = walls if walls is not None else roof.solid
    key = "whole" if walls is not None else f"whole_block:{hash((b.polygon.wkb, float(b.base_z), float(b.roof_z)))}"
    if holder._memo is None:
        holder._memo = {}
    hit = holder._memo.get(key)
    if hit is not None and hit[0] is roof.solid:
        return hit[1]
    out = joined(walls if walls is not None else Solid.from_prism(b.polygon, b.base_z, b.roof_z), roof.solid)
    marks = {**((walls.marks if walls is not None else None) or {}), **(roof.solid.marks or {})}
    if marks and out.marks is None:  # lines hidden or softened with the Eraser stay so
        out = out.with_marks(out.carried_marks(marks))
    holder._memo[key] = (roof.solid, out)
    return out


# =========================================================================== face kinds
def face_kinds(solid: Solid, outline: Polygon, thickness: float) -> np.ndarray:
    """ROOF for each face of a roof piece, except vertical faces that stand on the walls' top outline (a gable
    triangle, a parapet's outer face) or are taller than max(0.5 m, 2 x thickness): those are WALL, so they take the
    walls' colour and texture; the sides of a Cut look like the face it was cut from."""
    out = np.full(len(solid.faces), ROOF, dtype=np.int8)
    edge = outline.boundary
    tall = max(0.5, 2.0 * float(thickness))
    inner_tall = max(0.28, 1.45 * float(thickness))
    normals = solid.normals()
    for f, face in enumerate(solid.faces):
        if abs(normals[f][2]) > 0.01:
            continue
        pts = solid.vertices[face[0]]
        h = float(pts[:, 2].max() - pts[:, 2].min())
        if h > tall:
            out[f] = WALL
        elif all(edge.distance(Point(x, y)) < 0.01 for x, y in pts[:, :2]):
            out[f] = WALL
        elif h > inner_tall:
            mid = pts[:, :2].mean(axis=0)
            if outline.contains(Point(float(mid[0]), float(mid[1]))):
                out[f] = WALL
    if solid.zones:  # a Cut's sides look like the face it was cut from, as in the walls (Solid.roof_faces)
        is_roof = out == ROOF
        solid._zone_looks(is_roof)
        out = np.where(is_roof, ROOF, WALL).astype(np.int8)
    return out


from .roof_complex import (  # noqa: E402, F401
    ADDON_KINDS,
    ADDON_LABELS,
    add_roof_addon,
    apply_addons,
    autofold_lift_edge,
    autofold_lift_ridge,
    autofold_lift_vertex,
    build_multi_tier_solid,
    clear_roof_addons,
    dutch_gable_facets,
    is_complex_footprint,
    snap_addon_to_roof,
    straight_skeleton_facets,
    transform_addons,
)
