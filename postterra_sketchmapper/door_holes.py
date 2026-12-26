"""The hole a ready-made door or window is set in goes with it (no Qt).

designs.place_in_wall pushes a recess into the wall's own faces and puts the frame in it as a component copy; nothing
in the design holds the two together. A frame moved on its own left its hole behind and was gone from view in the solid
wall. So Project.item_pose, the snapshot each move, turn or stretch starts from, keeps where the holes of the doors in it
are (:func:`start`), and Project._apply_transform has them follow (:func:`follow`): the old hole is closed, and there is
one where the door is now, if it is in a wall there. Each step starts from the walls as they were, so the steps of a drag
don't add up and a wall that the door only passes over is left as it was.

A wall pull moves the holes with the wall itself (room_ops.push_wall_face) and does without this."""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import shapely
from shapely.geometry import Polygon

from . import opening_fit, wall_hole
from .solid import face_axes
from .wall_hole import FLUSH, SAME, Hole, tried


@dataclass
class Door:
    gid: int | None
    shape: np.ndarray  # (N, 2) the outline of its hole, in its own axes (right, up)
    depth: float
    was: np.ndarray | None  # where it stood (4x4); None: a new copy
    host: int | None = None  # the building its hole is in


@dataclass
class Holes:
    """The doors and windows of a pose, and the buildings they have changed since, as they were."""
    doors: list
    going: frozenset  # the buildings that move with them
    hidden: set = field(default_factory=set)  # the buildings out of sight: a hole goes in the wall that is seen
    before: dict = field(default_factory=dict)  # {building id: (Building, its painted faces)}
    closed: tuple = ((), {})  # (the doors that went, {building id: it without their holes})
    walls: "Walls" = field(default_factory=lambda: Walls())
    boxes: dict = field(default_factory=dict)  # {going or not: the boxes of those buildings} (see _near)
    others: tuple | None = None  # the doors of the design that stay (see _others)


# ---------------------------------------------------------------------------------------------- holes in a building
def _solids(b) -> dict:
    from .project import _solid_of

    return {"walls": _solid_of(b)} | ({} if b.roof is None else {"roof": b.roof.solid})


class Walls:
    """The solids of buildings near the origin (wall_hole.moved_near), made once each."""

    def __init__(self):
        self.kept = {}  # {id: (Building, how far it was moved, {"walls", "roof": Solid})}

    def of(self, b) -> tuple:
        row = self.kept.get(id(b))
        if row is None:
            shift = wall_hole.shift_near((*b.polygon.bounds[:2], b.base_z))
            row = (b, shift, {k: wall_hole.moved_near(s, shift) for k, s in _solids(b).items()})
            self.kept[id(b)] = row
        return row[1:]

    def holes(self, b, doors) -> list:
        """The holes of *doors* [(Door, where it is)] near the solids of building *b*."""
        shift, _near = self.of(b)
        return [Hole(d.shape, d.depth, m, shift) for d, m in doors]

    def host(self, b, d: Door, m) -> bool:
        """Is the door in a wall of *b*?"""
        return tried(self.holes(b, [(d, m)])[0].on_wall, self.of(b)[1]) is not None

    def blocks(self, b, d: Door, m) -> list:
        """The space the hole of the door takes in *b* (Hole.blocks)."""
        near = self.of(b)[1]
        hole = tried(self.holes(b, [(d, m)])[0].on_wall, near)
        return [] if hole is None else tried(hole.blocks, near) or []

    def without(self, b, doors):
        """*b* with the holes of *doors* filled; None when it has none of them."""
        holes, near = self.holes(b, doors), self.of(b)[1]
        new = wall_hole.fill_holes(near, holes)
        return self._made_of(b, new, {k: wall_hole.zones_after(near[k], filled=holes) for k in new})

    def cut(self, b, doors) -> tuple:
        """(*b* with the holes of *doors* or None, [which of the doors are in no wall of it])."""
        holes, near = self.holes(b, doors), self.of(b)[1]
        new, cut, left = wall_hole.cut_holes(near, holes)
        zones = {k: [(P, h) for P, h in cut[k] if any(name == "roof" for name, _f, _p in h.wall)] for k in new}
        return self._made_of(b, new, {k: wall_hole.zones_after(near[k], cut=zones[k]) for k in new}), left

    def _made_of(self, b, new: dict, zones: dict):
        from .project import _with_solid

        if not new:
            return None
        shift, near = self.of(b)
        new = {k: wall_hole.back_in_place(near[k], s, shift, zones[k]) for k, s in new.items()}
        nb = tried(_with_solid, b, new["walls"]) if "walls" in new else b
        if nb is None:
            return None
        return replace(nb, roof=replace(b.roof, solid=new["roof"])) if "roof" in new else nb


# ---------------------------------------------------------------------------------------------- in the project
def _near(prj, holes: Holes, d: Door, m, going: bool = False) -> list:
    """The buildings whose box the hole of a door at *m* touches, those that are seen first: of those that stay, or of
    those *going* with the doors."""
    if going not in holes.boxes:
        rows = sorted((b for b in prj.buildings if (b.id in holes.going) == going), key=lambda b: b.id in holes.hidden)
        top = [max(b.roof_z, b.top_z if b.top_z is not None else b.roof_z,
                   b.roof.top() if b.roof is not None else b.roof_z) for b in rows]
        xy = np.array([b.polygon.bounds for b in rows], float).reshape(-1, 4)
        holes.boxes[going] = ([b.id for b in rows], np.column_stack([xy[:, :2], [b.base_z for b in rows]]) - FLUSH,
                              np.column_stack([xy[:, 2:], top]) + FLUSH)
    ids, lo, hi = holes.boxes[going]
    P = m[:3, 3] + np.asarray(d.shape, float) @ m[:3, [0, 2]].T
    hit = np.all(P.min(axis=0) <= hi, axis=1) & np.all(P.max(axis=0) >= lo, axis=1)
    return [ids[i] for i in np.flatnonzero(hit)]


def _doors(prj, gids) -> list:
    from . import designs, room_ops

    return [Door(g.id, designs.opening_shape(key, vals), float(vals["depth"]), np.array(g.matrix, float))
            for g, key, vals in room_ops.wall_designs(prj, gids)]


def _hidden(prj) -> set:
    """The buildings out of sight: on a hidden tag or storey, or with the window's own Hide."""
    view = getattr(prj, "hidden_in_view", None)
    return set(prj.hidden_items()[0]) | (set() if view is None else set(view()[0]))


def start(prj, gids, going) -> Holes | None:
    """What :func:`follow` needs of the groups *gids*, before they move with the buildings *going*; None when no door or
    window among them leaves a wall behind."""
    gids = set(gids)
    doors = _doors(prj, gids) if gids else []
    if not doors:
        return None
    out, locked = Holes([], frozenset(int(i) for i in going), _hidden(prj)), prj.locked_items()[0]
    at = {b.id: b for b in prj.buildings}
    others = np.array([g.matrix for g in prj.groups if g.definition and g.id not in gids], float).reshape(-1, 4, 4)
    for d in _loose(prj, out, doors, at):  # (the wall of the others moves with them)
        hosts = {i: blocks for i in _near(prj, out, d, d.was) if (blocks := out.walls.blocks(at[i], d, d.was))}
        if hosts and len(hosts) > np.all(np.abs(others - d.was) <= SAME, axis=(1, 2)).sum():
            d.host = next((i for i in hosts if i not in locked), None)  # (not a copy still on its original)
        out.doors.append(d)
        deep = {round(row[2], 6) for row in hosts.get(d.host, [])}
        usual = d.depth * float(np.linalg.norm(d.was[:3, 1]))
        if len(deep) == 1 and min(deep) > usual + SAME and not _others(prj, out, d):
            d.depth *= min(deep) / usual  # it was made deeper by hand: it stays that deep
    return out if out.doors else None


def _loose(prj, holes: Holes, doors, at: dict) -> list:
    """Those of *doors* that are in no wall of the buildings (*at*: {id: Building}) that go where they go."""
    on, own = opening_fit.on_buildings(prj, holes.going), {g.id: set(g.models) for g in prj.groups}
    return [d for d in doors if not (own[d.gid] and own[d.gid] <= on) and not any(
        holes.walls.host(at[i], d, d.was) for i in _near(prj, holes, d, d.was, going=True))]


def _others(prj, holes: Holes, d: Door) -> list:
    """The doors that stay and stand in the hole *d* had, but not in its place: one on the other side of the same wall,
    say, whose hole runs into it."""
    if holes.others is None:
        mine = {e.gid for e in holes.doors} | {d.gid}
        stay = _doors(prj, {g.id for g in prj.groups if g.id not in mine})
        boxes = [np.stack(Hole(e.shape, e.depth, e.was).box()) for e in stay]
        holes.others = (stay, np.array(boxes, float).reshape(-1, 2, 3))
    stay, boxes = holes.others
    lo, hi = Hole(d.shape, d.depth, d.was).box()
    hit = np.all(np.minimum(hi, boxes[:, 1]) - np.maximum(lo, boxes[:, 0]) > SAME, axis=1)
    return [stay[i] for i in np.flatnonzero(hit) if not np.allclose(stay[i].was, d.was, rtol=0, atol=SAME)]


def _closed(prj, holes: Holes, doors, original) -> dict:
    """{building id: it without the holes *doors* came from}."""
    hosts, out = {}, {}
    for d in doors:
        if d.host is not None:
            hosts.setdefault(d.host, []).append(d)
    for bid, mine in hosts.items():
        b = original(bid)
        nb = None if b is None else holes.walls.without(b, [(d, d.was) for d in mine])
        if nb is None:
            continue
        near = {e.gid: e for d in mine for e in _others(prj, holes, d)}
        again = [(e, e.was) for e in near.values() if holes.walls.blocks(b, e, e.was)]
        out[bid] = (holes.walls.cut(nb, again)[0] if again else None) or nb  # (what was filled of theirs is cut again)
    return out


def follow(prj, holes: Holes | None, rebuild: bool = True) -> bool:
    """Close the holes the doors of *holes* came from and make them where the doors are now, from the walls as they were
    before the first step. Whether a building changed: with rebuild=False it is the caller who rebuilds the project."""
    if holes is None:
        return False
    went = []
    for d in holes.doors:
        g = prj.group(d.gid)
        m = None if g is None else np.asarray(g.matrix, float)  # (None: it was deleted)
        if m is None or d.was is None or not np.allclose(m, d.was, rtol=0, atol=1e-9):
            went.append((d, m))
    here = {b.id: b for b in prj.buildings}

    def original(bid):
        return holes.before[bid][0] if bid in holes.before else here.get(bid)

    key = tuple(d.gid for d, _m in went)
    if holes.closed[0] != key:
        holes.closed = (key, _closed(prj, holes, [d for d, _m in went], original))
    now, locked = dict(holes.closed[1]), prj.locked_items()[0]
    rows = [(d, m, [i for i in _near(prj, holes, d, m) if i not in locked]) for d, m in went if m is not None]
    while rows:  # each door in the first building it is in a wall of
        at, rows = {}, [row for row in rows if row[2]]
        for d, m, ids in rows:
            at.setdefault(ids.pop(0), []).append((d, m, ids))
        rows = []
        for bid, mine in at.items():
            b = now.get(bid) or original(bid)
            nb, left = (None, range(len(mine))) if b is None else holes.walls.cut(b, [row[:2] for row in mine])
            if nb is not None:
                now[bid] = nb
            rows += [mine[i] for i in left]
    changed = [bid for bid in sorted(set(now) | set(holes.before)) if bid in here]
    for bid in changed:
        if bid not in holes.before:
            holes.before[bid] = (here[bid], dict(prj.building_face_textures.get(bid, {})))
        b0, paint = holes.before[bid]
        nb = now.get(bid, b0)
        prj._put_building(b0, nb, paint, **(_same_parts(b0, nb) if paint and nb is not b0 else {}))
    if changed and rebuild:
        prj._rebuild(walls=changed)
    return bool(changed)


def _same_parts(b0, nb) -> dict:
    """{"walls" and "faces": {face of *nb*: the face of *b0* it was}} for the walls and the roof, where lines part a
    wall: the numbers of the faces change with a hole, and each part keeps its own paint (Project._put_roof)."""
    was, now = _solids(b0), _solids(nb)
    out = {"walls": {} if b0.solid is None else _parts(was["walls"], now["walls"])}
    if "roof" in was and "roof" in now:
        out["faces"] = _parts(was["roof"], now["roof"])
    return out


def _parts(s0, s1) -> dict:
    """{face of *s1*: the face of *s0* it covers most of}, in the planes where *s0* has more than one."""
    if s0 is s1:
        return {}
    N0, N1 = s0.normals(), s1.normals()
    at0, at1 = (np.array([s.vertices[f[0][0]] for f in s.faces]) for s in (s0, s1))
    out, first = {}, {}
    for f, n in enumerate(N1):
        olds = np.flatnonzero((N0 @ n > 0.9999) & (np.abs((at0 - at1[f]) @ n) < SAME))
        if len(olds) < 2:
            continue
        o, (u, v) = at0[olds[0]], face_axes(N0[olds[0]])

        def flat(s, g):
            rings = [np.column_stack([(s.vertices[r] - o) @ u, (s.vertices[r] - o) @ v]) for r in s.faces[g]]
            return Polygon(rings[0], rings[1:]).buffer(0)

        for g in olds:
            first.setdefault((olds[0], g), None)
            if first[olds[0], g] is None:
                first[olds[0], g] = flat(s0, g)
        mine = flat(s1, f)
        over = [mine.intersection(first[olds[0], g]).area for g in olds]
        if max(over) > 0:
            out[f] = int(olds[int(np.argmax(over))])
    return out


def add(prj, gids, own=()) -> None:
    """Holes for the new copies *gids* of doors and windows, those that are in a wall without one. A door that was
    copied with its wall, one of the buildings *own*, has its hole there."""
    doors = _doors(prj, set(gids)) if gids else []
    if doors:
        _make(prj, doors, own)


def _make(prj, doors, own) -> None:
    at = {b.id: b for b in prj.buildings}
    doors = [replace(d, was=None) for d in _loose(prj, Holes([], frozenset(int(i) for i in own)), doors, at)]
    if doors:
        follow(prj, Holes(doors, frozenset(), _hidden(prj)))


def _alike(d: Door, e: Door) -> bool:
    return (d.shape.shape == e.shape.shape and np.allclose(d.shape, e.shape, rtol=0, atol=SAME)
            and abs(d.depth - e.depth) < SAME and np.allclose(d.was, e.was, rtol=0, atol=SAME))


def made_again(prj, left: Holes | None, gids, own=()) -> None:
    """After other things were put in the place of the doors of *left* (:func:`start`; another component, or what the
    component has in it now): the holes of those that are gone are closed, and the doors among the groups *gids* get
    theirs, unless a door just like it was there. *own*: the buildings that came with them."""
    old, new = [] if left is None else list(left.doors), _doors(prj, set(gids)) if gids else []
    for d in list(new):
        same = next((e for e in old if _alike(d, e)), None)
        if same is not None:
            old.remove(same)
            new.remove(d)
    if old:
        follow(prj, replace(left, doors=[replace(d, gid=None) for d in old]))
    if new:
        _make(prj, new, own)
