"""Walls from an AutoCAD floor plan: the double lines of the wall layers raised to solid walls, with the doors and
windows of other layers or blocks cut out (no Qt).

How the walls are found: the wall lines are closed where they stop (at a door), and cut the plan into areas. An area no
wider than the thickest wall is wall, whatever its corners and T-junctions look like; the rest is rooms.

How an opening is found: a gap in a wall is measured from the wall's end to the wall it looks at. A door or window
symbol in the gap says what it is: its sill and lintel are built. A symbol on a wall that runs on is cut out of it. A
gap with no symbol stays open from floor to top."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon
from shapely.geometry.polygon import orient

from .dxf_import import _PATH_TYPES, MAX_BLOCK_DEPTH, _flatten
from .solid import Solid

THINNEST = 0.04  # m
WIDEST_GAP = 8.0  # m: a garage door
NARROWEST = 0.3  # m: a smaller opening is none
JOIN = 0.02  # m: lines that miss each other by this much still meet
MAX_SEGMENTS = 60_000
MAX_ITEMS = 5_000

_WORDS = {"wall": r"wall|dinding|tembok|mauer|wand\b|\bmur\b|\bmuro|parede",
          "door": r"door|pintu|\btur\b|tuer|porte|puerta|\bdr\d*\b",
          "window": r"window|wind|tingkap|jendela|fenster|fenetre|ventana|glaz|\bwin\b|\bwdw"}


def guess_role(name: str) -> str:
    """"wall", "door", "window" or "" by a layer's or a block's name."""
    low = re.sub(r"[_\-.$|/\\]", " ", name.lower())
    for role in ("door", "window", "wall"):
        if re.search(_WORDS[role], low):
            return role
    return ""


def blocks_used(drawing) -> list:
    """(name, how many) of the blocks the plan itself inserts, the most first."""
    count: dict = {}
    if drawing.doc is not None:
        for e in drawing.doc.modelspace():
            if e.dxftype() == "INSERT" and drawing.doc.blocks.get(e.dxf.get("name", "")) is not None:
                name = e.dxf.name
                count[name] = count.get(name, 0) + max(1, int(e.dxf.get("row_count", 1) or 1)) * max(
                    1, int(e.dxf.get("column_count", 1) or 1))
    return sorted(count.items(), key=lambda r: (-r[1], r[0].lower()))


@dataclass
class Settings:
    layers: dict  # layer name -> "wall" | "door" | "window"
    blocks: dict = field(default_factory=dict)  # block name -> "door" | "window"
    unit_scale: float = 1.0
    height: float = 3.0
    door_head: float = 2.1
    window_sill: float = 0.9
    window_head: float = 2.1
    thickest: float = 0.4

    def check(self) -> None:
        for what, v in (("unit scale", self.unit_scale), ("wall height", self.height), ("door height", self.door_head),
                        ("window's top", self.window_head), ("thickest wall", self.thickest)):
            if not math.isfinite(v) or v <= 0:
                raise ValueError(f"The {what} must be more than 0.")
        if not math.isfinite(self.window_sill) or self.window_sill < 0:
            raise ValueError("The window's sill can't be under the floor.")
        if self.window_sill >= self.window_head:
            raise ValueError("The window's top must be higher than its sill.")


@dataclass
class Opening:
    kind: str  # "door" | "window"
    polygon: Polygon  # its place in the wall, metres in the drawing's coordinates
    sill: float
    head: float
    width: float


@dataclass
class Plan:
    """What :func:`find` found, in metres and in the drawing's own coordinates."""

    walls: list  # Polygon, doors and windows filled in
    openings: list  # Opening
    gaps: list  # (polygon, width) of the gaps that stay open
    unused: int  # door and window symbols no wall was found for
    base_z: float | None = None

    def said(self) -> str:
        def n(k, word):
            return f"{k:,} {word}{'' if k == 1 else 's'}"

        kinds = [o.kind for o in self.openings]
        text = (f"{n(len(self.walls), 'wall piece')}, {n(kinds.count('door'), 'door')}, "
                f"{n(kinds.count('window'), 'window')}")
        if self.gaps:
            text += f", {n(len(self.gaps), 'gap')} left open"
        if self.unused:
            text += f"; {n(self.unused, 'door or window symbol')} with no wall near"
        return text


# ---------------------------------------------------------------------- walls
def _wall_lines(drawing, names, scale) -> tuple:
    """(lines as (n, 2, 2) in metres, the height they are drawn at or None)."""
    rows, zs = [], []
    for name in names:
        for a, b, z in drawing.segments.get(name, ()):
            rows.append((a, b))
            zs.append(z)
        for sh in drawing.shapes:
            if sh.layer == name:
                ring = np.asarray(sh.ring, float)
                rows += list(zip(map(tuple, ring), map(tuple, np.roll(ring, -1, axis=0))))
                zs.append(sh.z)
    if not rows:
        return np.zeros((0, 2, 2)), None
    if len(rows) > MAX_SEGMENTS:
        raise ValueError(f"The wall layers have {len(rows):,} lines; a plan may have up to {MAX_SEGMENTS:,}. Choose "
                         "fewer layers.")
    z = float(np.median(zs)) * scale
    return np.array(rows, float) * scale, (None if abs(z) < 1e-9 else z)


def _noded(lines: np.ndarray):
    """The lines cut where they cross, with ends that nearly touch a line drawn on to it."""
    geo = shapely.linestrings(lines)
    geo = geo[shapely.length(geo) > 1e-6]
    net = shapely.union_all(shapely.set_precision(geo, 1e-4))
    ends, _dirs = _loose_ends(net)
    if len(ends):
        pieces = shapely.get_parts(net)
        tree = shapely.STRtree(pieces)
        extra = []
        for p in shapely.points(ends):
            best = None
            for k in tree.query(shapely.buffer(p, JOIN)):
                d = pieces[k].distance(p)
                if 1e-9 < d <= JOIN and (best is None or d < best[0]):
                    best = (d, shapely.shortest_line(p, pieces[k]))
            if best is not None:
                extra.append(best[1])
        if extra:
            net = shapely.union_all(shapely.set_precision(np.array([net, *extra]), 1e-4))
    return net


def _loose_ends(net) -> tuple:
    """(points, directions) of the line ends nothing else meets; a direction looks on past the end."""
    ends: dict = {}
    for g in shapely.get_parts(net):
        xy = shapely.get_coordinates(g)
        for p, q in ((xy[0], xy[1]), (xy[-1], xy[-2])):
            ends.setdefault((round(p[0], 4), round(p[1], 4)), []).append((p, p - q))
    rows = [v[0] for v in ends.values() if len(v) == 1]
    if not rows:
        return np.zeros((0, 2)), np.zeros((0, 2))
    d = np.array([r[1] for r in rows])
    return np.array([r[0] for r in rows]), d / np.linalg.norm(d, axis=1)[:, None]


def _closed_ends(net, thickest: float) -> list:
    """The short lines that close a wall where its two lines just stop."""
    from scipy.spatial import cKDTree

    pts, dirs = _loose_ends(net)
    if len(pts) < 2:
        return []
    pairs = []
    for i, j in cKDTree(pts).query_pairs(thickest * 1.05):
        v = pts[j] - pts[i]
        length = float(np.linalg.norm(v))
        if length >= THINNEST and dirs[i] @ dirs[j] > 0.9 and max(abs(v @ dirs[i]), abs(v @ dirs[j])) < 0.5 * length:
            pairs.append((length, i, j))
    out, used = [], set()
    for _length, i, j in sorted(pairs):
        if i not in used and j not in used:
            used |= {i, j}
            out.append(LineString([pts[i], pts[j]]))
    return out


def _is_wall(face: Polygon, thickest: float) -> bool:
    """Is the area a wall: no wider than the thickest one? (Where walls meet, it is a little wider.)"""
    if 2 * face.area / max(face.length, 1e-9) < THINNEST / 2:
        return False
    inner = face.buffer(-thickest * 0.52, join_style="mitre")
    return inner.is_empty or (inner.area < 0.5 * thickest ** 2 and inner.area < 0.1 * face.area)


def wall_area(lines: np.ndarray, thickest: float):
    """The walls between pairs of *lines* ((n, 2, 2) in metres), as one shapely area."""
    if not len(lines):
        return Polygon()
    net = _noded(lines)
    close = _closed_ends(net, thickest)
    if close:
        net = shapely.union_all(np.array([net, *close]))
    faces = [f for f in shapely.get_parts(shapely.polygonize(shapely.get_parts(net)))
             if f.area > 1e-4 and _is_wall(f, thickest)]
    return shapely.union_all(faces).simplify(1e-4) if faces else Polygon()


# ---------------------------------------------------------------------- openings
def _parts_of(insert) -> list:
    try:
        if int(insert.dxf.get("row_count", 1) or 1) * int(insert.dxf.get("column_count", 1) or 1) > 1:
            return [p for one in insert.multi_insert() for p in one.virtual_entities()]
        return list(insert.virtual_entities())
    except Exception:  # noqa: BLE001 - a block that can't be placed
        return []


def _items(drawing, s: Settings) -> list:
    """(kind, (n, 2) points in metres) of each door or window symbol."""
    roles = {k.lower(): v for k, v in s.layers.items() if v in ("door", "window")}
    blocks = {k.lower(): v for k, v in s.blocks.items() if v in ("door", "window")}
    walls = {k.lower() for k, v in s.layers.items() if v == "wall"}
    out, loose = [], {"door": [], "window": []}

    def points(e):
        from ezdxf import path as dxfpath

        if e.dxftype() not in _PATH_TYPES:
            return None
        try:
            p = dxfpath.make_path(e)
            return _flatten(p)[:, :2] * s.unit_scale if len(p) else None
        except (TypeError, ValueError):
            return None

    def inside(insert, layer, depth) -> list:
        rows = []
        for e in _parts_of(insert):
            own = e.dxf.get("layer", "0") or "0"
            own = layer if own == "0" else own
            if e.dxftype() == "INSERT":
                if depth < MAX_BLOCK_DEPTH:
                    rows += inside(e, own, depth + 1)
            elif own.lower() not in walls:
                p = points(e)
                if p is not None and len(p) > 1:
                    rows.append(p)
        return rows

    def walk(entities, layer, depth):
        for e in entities:
            if len(out) > MAX_ITEMS:
                return
            own = e.dxf.get("layer", "0") or "0"
            own = layer if layer is not None and own == "0" else own
            kind = roles.get(own.lower())
            if e.dxftype() == "INSERT":
                kind = blocks.get(str(e.dxf.get("name", "")).lower(), kind)
                if kind:
                    rows = inside(e, own, depth + 1)
                    if rows:
                        out.append((kind, np.vstack(rows)))
                elif depth < MAX_BLOCK_DEPTH:
                    walk(_parts_of(e), own, depth + 1)
            elif kind:
                p = points(e)
                if p is not None and len(p) > 1:
                    loose[kind].append(LineString(p))

    walk(drawing.doc.modelspace() if drawing.doc is not None else (), None, 0)
    for kind, lines in loose.items():  # lines that touch are one symbol
        lines = lines[:MAX_SEGMENTS]
        if lines:
            spots = shapely.get_parts(shapely.union_all(shapely.buffer(np.array(lines), JOIN)))
            tree = shapely.STRtree(spots)
            member: dict = {}
            for ln in lines:
                member.setdefault(int(tree.nearest(ln)), []).append(shapely.get_coordinates(ln))
            out += [(kind, np.vstack(rows)) for rows in member.values()]
    return out[:MAX_ITEMS]


def _gaps(walls, thickest: float) -> list:
    """(polygon, direction, width) of the gaps wall ends look across."""
    ends = []
    for g in shapely.get_parts(walls):
        g = orient(g, 1.0)
        for ring in (g.exterior, *g.interiors):
            xy = np.asarray(ring.coords)[:-1, :2]
            n = len(xy)
            for i in range(n):
                a, b = xy[i], xy[(i + 1) % n]
                v = b - a
                t = float(np.linalg.norm(v))
                if not THINNEST <= t <= thickest * 1.05:
                    continue
                v = v / t
                out = np.array([v[1], -v[0]])  # the wall is on the left
                before, then = a - xy[i - 1], xy[(i + 2) % n] - b
                if before @ out > 0.9 * np.linalg.norm(before) and -(then @ out) > 0.9 * np.linalg.norm(then):
                    ends.append((a, b, out))
    found = []
    shapely.prepare(walls)
    for a, b, out in ends:
        hits = []
        for k in (0.15, 0.5, 0.85):
            p = a + k * (b - a)
            hit = LineString([p + out * 1e-3, p + out * WIDEST_GAP]).intersection(walls)
            hits.append(WIDEST_GAP if hit.is_empty else shapely.Point(p).distance(hit))
        near = min(hits)
        if sum(h < WIDEST_GAP for h in hits) < 2 or near < 0.02:
            continue
        rect = orient(Polygon([a, a + out * near, b + out * near, b]), 1.0)
        if any(rect.intersection(o[0]).area > 0.5 * min(rect.area, o[0].area) for o in found):
            continue
        found.append((rect, out, near))
    return found


def _across(points: np.ndarray, along: np.ndarray) -> tuple:
    s = points @ along
    return float(s.min()), float(s.max())


def find(drawing, s: Settings) -> Plan:
    """Walls, doors and windows of the plan. Changes nothing."""
    s.check()
    if drawing.doc is None:
        raise ValueError("Read the drawing again: only its outlines are known.")
    names = [n for n, r in s.layers.items() if r == "wall"]
    if not names:
        raise ValueError("Choose at least one layer with the wall lines.")
    lines, z = _wall_lines(drawing, names, s.unit_scale)
    middle = lines.reshape(-1, 2).mean(axis=0).round() if len(lines) else np.zeros(2)  # real-world numbers are big
    walls = wall_area(lines - middle, s.thickest)
    if walls.is_empty:
        raise ValueError(f"No walls up to {s.thickest:g} m thick were found between the lines of "
                         f"{', '.join(names)}. Check the drawing's unit, the layer and the thickest wall.")
    items = [(kind, p - middle) for kind, p in _items(drawing, s)]
    gaps = _gaps(walls, s.thickest)
    used = [None] * len(gaps)
    rest = []
    for kind, pts in items:
        best = None
        hull = shapely.MultiPoint(pts).convex_hull.buffer(0.02)
        for i, (rect, along, width) in enumerate(gaps):
            if width < NARROWEST or not hull.intersects(rect):
                continue
            cut = hull.intersection(rect.buffer(0.1, join_style="mitre"))
            lo, hi = _across(shapely.get_coordinates(cut), along)
            share = (hi - lo) / (width + 0.04)
            if share > 0.5 and (best is None or share > best[0]):
                best = (share, i)
        if best is None:
            rest.append((kind, pts, hull))
        elif used[best[1]] != "door":
            used[best[1]] = kind
    openings = [_opening(kind, rect, width, s) for (rect, _along, width), kind in zip(gaps, used) if kind]
    on_wall, unused = [], 0
    for kind, pts, hull in rest:
        if any(hull.intersection(g[0]).area > 0.5 * min(hull.area, g[0].area) for g, u in zip(gaps, used) if u):
            continue  # another line of a symbol that has its place
        spot = _on_wall(walls, pts, hull, s.thickest)
        if spot is None:
            unused += 1
            continue
        rect, along = spot
        for k, (other_kind, other, other_along) in enumerate(on_wall):
            if abs(other_along @ along) > 0.99 and rect.intersection(other).area > 0.3 * min(rect.area, other.area):
                both = shapely.union_all([rect, other]).minimum_rotated_rectangle
                on_wall[k] = ("door" if "door" in (kind, other_kind) else kind, both, along)
                break
        else:
            on_wall.append((kind, rect, along))
    for kind, rect, along in on_wall:
        lo, hi = _across(shapely.get_coordinates(rect), along)
        openings.append(_opening(kind, rect, hi - lo, s))

    def back(g):
        return shapely.transform(g, lambda xy: xy + middle)

    filled = shapely.union_all([walls, *(o.polygon.buffer(1e-4, join_style="mitre") for o in openings
                                         if not walls.covers(o.polygon.buffer(-1e-3)))]).simplify(5e-4)
    filled = filled.buffer(0)
    pieces = [orient(back(g), 1.0) for g in shapely.get_parts(filled) if g.area > 1e-3]
    for o in openings:
        o.polygon = back(o.polygon)
    return Plan(pieces, openings, [(back(g[0]), g[2]) for g, u in zip(gaps, used) if not u and g[2] >= NARROWEST],
                unused, z)


def _opening(kind, rect, width, s: Settings) -> Opening:
    door = kind == "door"
    return Opening(kind, rect, 0.0 if door else s.window_sill, s.door_head if door else s.window_head, width)


def _on_wall(walls, pts, hull, thickest: float):
    """(rectangle through the wall, direction of the wall) of a symbol drawn on a wall that runs on, or None."""
    near = hull.buffer(0.05 + thickest / 2)
    edges = []
    for g in shapely.get_parts(walls):
        if not g.intersects(near):
            continue
        for ring in (g.exterior, *g.interiors):
            xy = np.asarray(ring.coords)[:, :2]
            for a, b in zip(xy[:-1], xy[1:]):
                part = LineString([a, b]).intersection(near).length
                if part > 0:
                    edges.append((part, a, b))
    best = None
    for _part, a, b in sorted(edges, key=lambda r: -r[0])[:4]:
        u = (b - a) / np.linalg.norm(b - a)
        n = np.array([-u[1], u[0]])
        lo, hi = _across(pts, u)
        if not NARROWEST <= hi - lo <= WIDEST_GAP:
            continue
        v0, v1 = _across(pts, n)
        mid = (lo + hi) / 2
        ray = LineString([u * mid + n * (v0 - 0.5), u * mid + n * (v1 + 0.5)]).intersection(walls)
        for piece in shapely.get_parts(ray):
            if not THINNEST <= piece.length <= thickest * 1.2:
                continue
            w0, w1 = _across(shapely.get_coordinates(piece), n)
            off = max(0.0, w0 - v1, v0 - w1)
            rect = Polygon([u * lo + n * w0, u * hi + n * w0, u * hi + n * w1, u * lo + n * w1])
            if rect.intersection(walls).area > 0.9 * rect.area and off < 0.1 and (best is None or off < best[0]):
                best = (off, orient(rect, 1.0), u)
    return None if best is None else best[1:]


# ---------------------------------------------------------------------- solids
def wall_solid(region: Polygon, z0: float, z1: float, openings) -> Solid | None:
    """The walls over *region* from *z0* to *z1* with the *openings* [(polygon, low, high)] taken out; None when there
    is nothing to take out."""
    cuts = []
    for poly, low, high in openings:
        low, high = max(z0, low), min(z1, high)
        g = poly.buffer(2e-4, join_style="mitre").intersection(region)
        g = max(shapely.get_parts(g), key=lambda p: p.area, default=None)
        if high - low > 1e-3 and g is not None and g.geom_type == "Polygon" and g.area > 1e-4:
            cuts.append((g, low, high))
    if not cuts:
        return None
    levels = [z0]
    for z in sorted({z1, *(c[1] for c in cuts), *(c[2] for c in cuts)}):
        if z - levels[-1] > 1e-4:
            levels.append(z)
    V, faces = [], []

    def loop(xy, z):
        n = len(V)
        V.extend((x, y, z) for x, y in xy)
        return list(range(n, n + len(xy)))

    def flat(area, z, up):
        for p in shapely.get_parts(area):
            if p.geom_type == "Polygon" and p.area > 1e-5:
                p = orient(p, 1.0)
                rings = [loop(np.asarray(r.coords)[:-1, :2], z) for r in (p.exterior, *p.interiors)]
                faces.append(rings if up else [r[::-1] for r in rings])

    shapes = []  # the area that is solid in each storey between two levels
    for low, high in zip(levels[:-1], levels[1:]):
        mid = (low + high) / 2
        gone = [c[0] for c in cuts if c[1] < mid < c[2]]
        left = region.difference(shapely.union_all(gone)) if gone else region
        shapes.append(shapely.multipolygons([p for p in shapely.get_parts(left)
                                             if p.geom_type == "Polygon" and p.area > 1e-5]))
    for k, z in enumerate(levels):
        below = shapes[k - 1] if k else Polygon()
        above = shapes[k] if k < len(shapes) else Polygon()
        flat(below.difference(above), z, True)
        flat(above.difference(below), z, False)
    for low, high, area in zip(levels[:-1], levels[1:], shapes):
        for p in shapely.get_parts(area):
            p = orient(p, 1.0)
            for r in (p.exterior, *p.interiors):
                xy = np.asarray(r.coords)[:, :2]
                for a, b in zip(xy[:-1], xy[1:]):
                    n = len(V)
                    V.extend([(*a, low), (*b, low), (*b, high), (*a, high)])
                    faces.append([[n, n + 1, n + 2, n + 3]])
    out = _without_straight_corners(Solid._cleaned(V, faces, drop_degenerate=True).merged_coplanar())
    if not out.is_closed():
        raise ValueError("The walls could not be closed round their doors and windows. Try it with fewer layers.")
    return out


def _without_straight_corners(s: Solid) -> Solid:
    """Corners that only lie on a straight line of every face they belong to are dropped."""
    bent = set()
    for face in s.faces:
        for lp in face:
            p = s.vertices[lp]
            a, b = p - np.roll(p, 1, axis=0), np.roll(p, -1, axis=0) - p
            a = a / np.linalg.norm(a, axis=1)[:, None]
            b = b / np.linalg.norm(b, axis=1)[:, None]
            bent |= {i for i, x in zip(lp, np.linalg.norm(np.cross(a, b), axis=1)) if x > 1e-4}
    return Solid._cleaned(s.vertices, [[[i for i in lp if i in bent] for lp in face] for face in s.faces])


def build(prj, drawing, s: Settings, plan: Plan | None = None) -> list:
    """The walls of the plan into the project as buildings on the wall layer's tag (one undo step); returns them."""
    from .outlines import Building
    from .project import _with_solid
    from .structured_in import layer_names, put_layers

    plan = plan or find(drawing, s)
    wall_layer = next(n for n, r in s.layers.items() if r == "wall")
    info = drawing.layers.get(wall_layer)
    empty = not prj.buildings and not prj.models and prj.data is None
    off = np.asarray(prj.offset, float)[:3].copy()
    if empty:
        x0, y0, x1, y1 = shapely.union_all(plan.walls).bounds
        c = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
        off = np.array([round(c[0]), round(c[1]), 0.0]) if np.abs(c).max() > 1000 else np.zeros(3)

    def here(g):
        return shapely.transform(g, lambda xy: xy - off[:2])

    rows = []
    for region in plan.walls:
        poly = here(region)
        p = poly.representative_point()
        base = float(prj.ground_z((p.x, p.y)) if plan.base_z is None else plan.base_z - off[2])
        cuts = [(here(o.polygon), base + o.sill, base + o.head) for o in plan.openings if o.polygon.intersects(region)]
        rows.append((poly, base, wall_solid(poly, base, base + s.height, cuts)))
    prj.checkpoint()
    prj.offset = off
    put_layers(prj, [(wall_layer, info.color if info else (120, 120, 120), True)])
    layer = layer_names(prj, [wall_layer])[wall_layer]
    next_id = max((b.id for b in prj.buildings), default=0) + 1
    new = []
    for k, (poly, base, solid) in enumerate(rows):
        b = Building(polygon=orient(poly, 1.0), base_z=base, roof_z=base + s.height, id=next_id + k,
                     name="Walls" if len(rows) == 1 else f"Walls {k + 1}", layer=layer)
        new.append(b if solid is None else _with_solid(b, solid))
    prj.buildings += new
    prj._rebuild()
    if empty:
        from . import geodetect

        geodetect.place_drawing(prj, drawing.path)
    return new
