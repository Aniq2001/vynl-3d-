"""The floor plan model: walls, doors, windows, rooms and the pixel-to-metre scale.

A :class:`Plan` lives in the pixels of the straightened picture (x to the right, y down) and turns them into metres
(x to the right, y up) only on the way out, so the preview, the edits and the DXF all read one set of numbers.
Walls and openings are straight horizontal or vertical centre lines with a thickness; rooms are never edited by hand,
they are worked out again from the walls (:func:`rooms_from`) after every edit, keeping the names the user typed
(the geometry of the edits is in :mod:`edits`).
No Qt here: the dialog, the DXF writer and the 3D import all build on this file.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely.geometry import Point, Polygon, box
from shapely.ops import polylabel

from . import edits

DEFAULT_WALL_M = 0.20  # the typical wall thickness, used to guess the scale when nothing else is known
DOOR_M = 0.85  # an ordinary door's width: the first guess of the scale when a plan has a few doors alike
MIN_DOORS = 3  # that many of them
DOORS_ALIKE = 0.20  # widths this share apart are doors of one size
DOOR_WALL_MIN_M, DOOR_WALL_MAX_M = 0.05, 0.60  # doors that would make the typical wall thinner or thicker aren't doors
MIN_OPENING_M = 0.40  # a narrower gap drawn by hand is a slip of the mouse, not a door or window
LENGTHS_APART_DEG = 30.0  # two known lengths this far apart in direction give a scale each
MIN_ROOM_M2 = 0.8  # smaller free spaces are not rooms (a shaft, a gap between two walls)
SKIRT_M = 0.9  # a strip narrower than this along the picture's outside is not a room (a render's white wall sides)
_OUTSIDE_SHARE = 0.30  # how much of a strip's edge must touch the outside for it to be dropped
_OUTSIDE_NEAR_PX = 2.0  # "touches the outside" means within this many pixels of it
_SEAL_GAP_PX = 0.75  # mitred close radius (px) that seals <= 1.5 px wall/opening hairline leaks without rounding corners


def _body(x0: float, y0: float, x1: float, y1: float, thickness: float) -> Polygon:
    """The rectangle around a horizontal or vertical centre line: the line plus half the thickness each side."""
    h = thickness / 2.0
    if y0 == y1:
        return box(min(x0, x1), y0 - h, max(x0, x1), y0 + h)
    return box(x0 - h, min(y0, y1), x0 + h, max(y0, y1))


@dataclass
class Wall:
    """A wall's centre line (horizontal: ``y0 == y1`` and ``x0 < x1``; vertical: ``x0 == x1`` and ``y0 < y1``)."""

    x0: float
    y0: float
    x1: float
    y1: float
    thickness: float
    exterior: bool = False

    @property
    def horizontal(self) -> bool:
        return self.y0 == self.y1

    @property
    def length(self) -> float:
        return math.hypot(self.x1 - self.x0, self.y1 - self.y0)

    def polygon(self) -> Polygon:
        return _body(self.x0, self.y0, self.x1, self.y1, self.thickness)


@dataclass
class Opening:
    """A door or window: the gap along its wall's centre line, closed by a rectangle of the wall's thickness."""

    kind: str  # "door" or "window"
    x0: float
    y0: float
    x1: float
    y1: float
    thickness: float
    exterior: bool = False
    swing: int = 1  # +1 = default swing side across wall normal, -1 = flipped opposite side (In <-> Out)
    hinge: int = 0  # 0 = hinged at opening start a (min coord), 1 = hinged at opening end b (max coord)
    base: int = 0  # the side swing +1 means: 0 = the default rule, -1/+1 (picture px) = fixed when the user flipped it

    def __post_init__(self) -> None:
        self.swing = -1 if self.swing < 0 else 1
        self.hinge = 1 if self.hinge else 0

    @property
    def horizontal(self) -> bool:
        return self.y0 == self.y1

    @property
    def width(self) -> float:
        return math.hypot(self.x1 - self.x0, self.y1 - self.y0)

    def polygon(self) -> Polygon:
        return _body(self.x0, self.y0, self.x1, self.y1, self.thickness)


@dataclass(eq=False)
class Room:
    """A room: the free space between walls. ``closed`` is False when it only closes against the picture's outside."""

    name: str
    polygon: Polygon
    closed: bool = True

    def label_point(self) -> tuple[float, float]:
        """Where the name goes: the point furthest from every wall (pole of inaccessibility), to 1 px."""
        p = polylabel(self.polygon, 1.0)
        return (p.x, p.y)


@dataclass(frozen=True)
class Scale:
    """Metres per picture pixel along x and along y; ``guessed`` is True while it rests on the default wall size."""

    sx: float
    sy: float
    guessed: bool = True

    @classmethod
    def from_thickness(cls, thickness_px: float, metres: float, guessed: bool = False) -> Scale:
        if thickness_px <= 0 or metres <= 0:
            raise ValueError("The wall thickness and its size in metres must both be more than zero.")
        s = metres / thickness_px
        return cls(s, s, guessed)

    @classmethod
    def from_doors(cls, openings: list[Opening], thickness_px: float) -> Scale | None:
        """A guess from the doors: the largest group of doors about equally wide (the narrower on a tie) is
        :data:`DOOR_M` wide. None with fewer than :data:`MIN_DOORS` in it, or when *thickness_px* would then make no
        sensible wall."""
        widths = sorted(o.width for o in openings if o.kind == "door" and o.width > 0)
        group: list[float] = []
        for w in widths:
            alike = [v for v in widths if abs(v - w) <= DOORS_ALIKE * w]
            if len(alike) > len(group):
                group = alike
        if len(group) < MIN_DOORS:
            return None
        s = DOOR_M / float(np.median(group))
        if not DOOR_WALL_MIN_M <= thickness_px * s <= DOOR_WALL_MAX_M:
            return None
        return cls(s, s, True)

    @classmethod
    def from_lengths(cls, lengths: list[tuple[tuple, tuple, float]]) -> Scale:
        """From known lengths ``(point, point, metres)``. One length (or lengths running the same way) gives one
        scale for both directions; two that differ by 30 degrees or more give a separate scale for x and for y."""
        if not lengths:
            raise ValueError("Give at least one length.")
        rows = []
        for a, b, metres in lengths:
            dx, dy = b[0] - a[0], b[1] - a[1]
            if metres <= 0:
                raise ValueError("A length in metres must be more than zero.")
            if math.hypot(dx, dy) < 2.0:
                raise ValueError("A length must be at least 2 pixels long on the picture.")
            rows.append((dx, dy, metres))
        # uniform scale, least squares: minimise sum (len * s - m)^2
        num = sum(math.hypot(dx, dy) * m for dx, dy, m in rows)
        den = sum(dx * dx + dy * dy for dx, dy, _ in rows)
        uniform = num / den
        spread = max(_between(p, q) for p in lengths for q in lengths)
        if len(rows) >= 2 and spread >= LENGTHS_APART_DEG:
            a = np.array([[dx * dx, dy * dy] for dx, dy, _ in rows])
            m2 = np.array([m * m for _, _, m in rows])
            (u, v), *_ = np.linalg.lstsq(a, m2, rcond=None)
            if u > 0 and v > 0:
                return cls(math.sqrt(u), math.sqrt(v), False)
        return cls(uniform, uniform, False)


def _between(p: tuple, q: tuple) -> float:
    """The angle between two known lengths ``(point, point, metres)``, 0 to 90 degrees."""
    a, b = (math.degrees(math.atan2(e[1] - s[1], e[0] - s[0])) for s, e, _ in (p, q))
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def with_length(known: list[tuple], new: tuple) -> list[tuple]:
    """The known lengths once *new* is measured too: it replaces one that runs the same way (within 30 degrees, a
    length measured again), and one across it stays for the second scale. Never more than two."""
    kept = [k for k in known if _between(k, new) >= LENGTHS_APART_DEG]
    if len(kept) > 1:  # a slanted one between the two: the one nearer to its direction goes
        kept.remove(min(kept, key=lambda k: _between(k, new)))
    return [*kept, new]


def _polys(geom) -> list[Polygon]:
    """The polygons of any shapely geometry (a Polygon, a Multi/Collection, or empty)."""
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    return [p for g in getattr(geom, "geoms", []) for p in _polys(g)]


def _mask_polygons(mask: np.ndarray):
    """The True area of an H x W bool picture as one shapely geometry in picture pixels (pixel (row, col) covers
    x col..col+1, y row..row+1). Padded with False so shapes touching the picture's edge are closed there."""
    import contourpy

    h, w = mask.shape
    z = np.zeros((h + 2, w + 2), dtype=np.float32)
    z[1:-1, 1:-1] = mask
    xs = np.arange(-1, w + 1) + 0.5
    ys = np.arange(-1, h + 1) + 0.5
    gen = contourpy.contour_generator(xs, ys, z, fill_type=contourpy.FillType.OuterOffset)
    points, offsets = gen.filled(0.5, 2.0)
    polys = []
    for pts, offs in zip(points, offsets):
        rings = [pts[offs[k]:offs[k + 1]] for k in range(len(offs) - 1)]
        rings = [r for r in rings if len(r) >= 4]
        if rings:
            p = Polygon(rings[0], rings[1:])
            polys.append(p if p.is_valid else p.buffer(0))
    return shapely.union_all(polys) if polys else Polygon()


def rooms_from(walls: list[Wall], openings: list[Opening], outside: np.ndarray | None, scale: Scale) -> list[Room]:
    """The rooms of a set of walls (the spec's step 7).

    The wall mass is every wall body plus every opening's closing rectangle. The footprint is the mass with its holes
    filled, together with whatever the picture does not call outside (so an open balcony still gets its room). Rooms
    are the free parts of the footprint, minus specks under :data:`MIN_ROOM_M2` and narrow strips lying along the
    outside. A room is ``closed`` when it is a hole of the mass, ``False`` when it only closes against the outside.
    """
    bodies = [w.polygon() for w in walls] + [o.polygon() for o in openings]
    if not bodies:
        return []
    mass = shapely.union_all(bodies)
    # Seal sub-pixel / ~1 px hairline gaps between wall and opening faces (axis-aligned mitred close preserves exact
    # 90-degree corners and room areas while preventing a 1 px jamb or corner leak from emptying or merging rooms).
    expanded = mass.buffer(_SEAL_GAP_PX, join_style="mitre")
    sealed = expanded.buffer(-_SEAL_GAP_PX, join_style="mitre")
    if not sealed.is_valid:
        sealed = sealed.buffer(0)
    filled_exp = shapely.union_all([Polygon(p.exterior) for p in _polys(expanded)])
    filled = filled_exp.buffer(-_SEAL_GAP_PX, join_style="mitre")
    if not filled.is_valid:
        filled = filled.buffer(0)
    if sealed.is_empty or filled.is_empty:
        sealed = mass
        filled = shapely.union_all([Polygon(p.exterior) for p in _polys(mass)])
    out_geom = None
    footprint = filled
    if outside is not None and outside.any():
        out_geom = _mask_polygons(np.asarray(outside, dtype=bool)).difference(filled)  # rooms joined to it by a doorway
        h, w = outside.shape
        footprint = shapely.union_all([filled, box(0, 0, w, h).difference(out_geom)])
    near_out = out_geom.buffer(_OUTSIDE_NEAR_PX) if out_geom is not None and not out_geom.is_empty else None

    m2_per_px2 = scale.sx * scale.sy
    m_per_px = math.sqrt(m2_per_px2)
    kept: list[tuple[Polygon, bool]] = []
    for part in _polys(footprint.difference(sealed)):
        if part.area * m2_per_px2 < MIN_ROOM_M2:
            continue
        if near_out is not None:
            pole = polylabel(part, 1.0)
            if 2.0 * pole.distance(part.boundary) * m_per_px < SKIRT_M:
                edge = part.boundary
                if edge.length > 0 and edge.intersection(near_out).length / edge.length >= _OUTSIDE_SHARE:
                    continue
        closed = part.intersection(filled).area >= part.area * 0.999
        kept.append((part, closed))

    rooms = [Room("", p, c) for p, c in kept]
    keyed = []
    for r in rooms:
        x, y = r.label_point()
        keyed.append((math.floor(y * scale.sy), x, r))
    keyed.sort(key=lambda t: (t[0], t[1]))
    for n, (_, _, r) in enumerate(keyed, 1):
        r.name = f"Room {n}"
    return [r for _, _, r in keyed]


@dataclass(eq=False)
class Plan:
    """Everything found in a picture, in straightened-picture pixels, plus the scale to metres."""

    walls: list[Wall]
    openings: list[Opening]
    rooms: list[Room]
    scale: Scale
    thickness: float  # the typical wall thickness in px (new walls get it)
    origin_px: tuple[float, float]  # (left edge, bottom edge) of the wall mass at detection time = metres (0, 0)
    picture: np.ndarray | None = None  # H x W x 3 uint8, straightened
    outside: np.ndarray | None = None  # H x W bool, True = the picture's background outside the building
    homography: np.ndarray | None = None  # 3 x 3, original px -> straightened px
    notes: list[str] = field(default_factory=list)
    excluded: list[tuple[float, float]] = field(default_factory=list)  # label points of rooms the user deleted
    hidden: list[Room] = field(default_factory=list)  # rooms a change of scale made too small: their names come back

    # ---- metres
    def to_metres(self, x: float, y: float) -> tuple[float, float]:
        ox, oy = self.origin_px
        return ((x - ox) * self.scale.sx, (oy - y) * self.scale.sy)

    def room_area_m2(self, room: Room) -> float:
        return room.polygon.area * self.scale.sx * self.scale.sy

    def total_area_m2(self) -> float:
        return sum(self.room_area_m2(r) for r in self.rooms)

    def wall_mass(self):
        """The walls as solid (every wall body) with the gaps of doors and windows cut out."""
        solid = shapely.union_all([w.polygon() for w in self.walls]) if self.walls else Polygon()
        if not self.openings:
            return solid
        return solid.difference(shapely.union_all([o.polygon() for o in self.openings]))

    # ---- rooms
    def recompute_rooms(self) -> list[Room]:
        """Work the rooms out again from the walls. Every room keeps its name (:func:`edits.keep_names`), new ones get
        the next free "Room N", and a room holding a point the user deleted stays out. Returns the rooms that are
        gone."""
        new = rooms_from(self.walls, self.openings, self.outside, self.scale)
        new = [r for r in new if not any(r.polygon.covers(Point(p)) for p in self.excluded)]
        unnamed, gone = edits.keep_names(self.rooms, new)
        unnamed, self.hidden = edits.keep_names(self.hidden, unnamed)
        taken = {r.name for r in self.hidden} | {r.name for r in new if all(r is not u for u in unnamed)}
        n = 1
        for r in unnamed:
            while f"Room {n}" in taken:
                n += 1
            r.name = f"Room {n}"
            taken.add(r.name)
        self.rooms = new
        return gone

    def set_scale(self, scale: Scale) -> None:
        """Change the scale. Which spaces are big enough for a room depends on it, so the rooms are worked out again;
        the ones that drop out now come back with their names when the scale is put right."""
        self.scale = scale
        self.hidden += self.recompute_rooms()

    # ---- edits
    def snapped_wall(self, a: tuple, b: tuple, thickness: float | None = None) -> Wall:
        """The wall drawn from *a* to *b*: horizontal or vertical, on the line of a wall it continues, its ends on the
        centre lines of the walls they nearly reach (:func:`edits.snap_wall`)."""
        t = self.thickness if thickness is None else thickness
        horiz, lo, hi, pos = edits.snap_wall(a, b, t, self.walls, self.openings)
        return Wall(lo, pos, hi, pos, t) if horiz else Wall(pos, lo, pos, hi, t)

    def add_wall(self, a: tuple, b: tuple, thickness: float | None = None) -> Wall:
        """Add the wall drawn from *a* to *b* (see :meth:`snapped_wall`)."""
        wall = self.snapped_wall(a, b, thickness)
        if max(abs(b[0] - a[0]), abs(b[1] - a[1])) < 1.0 or wall.x1 + wall.y1 - wall.x0 - wall.y0 < 1.0:
            raise ValueError("That wall is too short.")
        self.walls.append(wall)
        self.recompute_rooms()
        return wall

    def add_opening(self, a: tuple, b: tuple, kind: str) -> Opening | None:
        """A door or window along the wall the drag from *a* to *b* runs along, clipped to that wall. None when it
        meets no wall, or less than :data:`MIN_OPENING_M` of one."""
        shortest = (MIN_OPENING_M / self.scale.sx, MIN_OPENING_M / self.scale.sy)
        found = edits.wall_for_opening(a, b, self.walls, shortest)
        if found is None:
            return None
        w, lo, hi = found
        if w.horizontal:
            op = Opening(kind, lo, w.y0, hi, w.y0, w.thickness, w.exterior)
        else:
            op = Opening(kind, w.x0, lo, w.x0, hi, w.thickness, w.exterior)
        self.openings.append(op)
        self.recompute_rooms()
        return op

    def _on_wall(self, o: Opening, w: Wall) -> bool:
        if o.horizontal != w.horizontal:
            return False
        if w.horizontal:
            return abs(o.y0 - w.y0) <= 0.5 and w.x0 - 0.5 <= (o.x0 + o.x1) / 2.0 <= w.x1 + 0.5
        return abs(o.x0 - w.x0) <= 0.5 and w.y0 - 0.5 <= (o.y0 + o.y1) / 2.0 <= w.y1 + 0.5

    def remove(self, item) -> None:
        """Remove a wall (with the openings on it and the ones it held at an end), an opening, or a room (which then
        stays out when rooms are worked out again)."""
        if isinstance(item, Wall):
            left = [w for w in self.walls if w is not item]
            self.openings = [o for o in self.openings if not self._on_wall(o, item)
                             and (edits.held(o, left) or not edits.held(o, self.walls))]
            self.walls = left
        elif isinstance(item, Opening):
            self.openings = [o for o in self.openings if o is not item]
        elif isinstance(item, Room):
            self.excluded.append(item.label_point())
            self.rooms = [r for r in self.rooms if r is not item]
        else:
            raise TypeError("Only a wall, an opening or a room can be removed.")
        self.recompute_rooms()

    def flip(self, opening: Opening) -> None:
        """Door to window and back. The closing rectangle is the same, so the rooms do not change."""
        opening.kind = "window" if opening.kind == "door" else "door"

    def flip_door_swing(self, opening: Opening) -> int:
        """Flip a door's swing direction (In <-> Out) across the wall normal and return the new swing (+1 or -1).
        From then on the door keeps the side the user gave it, whatever happens to the rooms."""
        self._fix_side(opening)
        return flip_door_swing(opening)

    def _fix_side(self, opening: Opening) -> None:
        if opening.kind == "door" and not opening.base:
            opening.base = default_door_swing_sign_px(self, opening)

    def flip_door_hinge(self, opening: Opening) -> int:
        """Flip a door's hinge end (Left <-> Right along the wall) and return the new hinge (0 or 1). The user has
        looked at this door, so it keeps its side too."""
        self._fix_side(opening)
        return flip_door_hinge(opening)

    def flip_door(self, opening_or_idx: Opening | int, *, swing: bool = False, hinge: bool = False) -> Opening:
        """Flip a door's swing and/or hinge end (accepts an :class:`Opening` or its index in ``self.openings``)."""
        op = self.openings[opening_or_idx] if isinstance(opening_or_idx, int) else opening_or_idx
        if op.kind != "door":
            raise ValueError("Only a door can be flipped.")
        if swing:
            self.flip_door_swing(op)
        if hinge:
            self.flip_door_hinge(op)
        return op

    def rename(self, room: Room, name: str) -> None:
        room.name = name

    # ---- undo
    def state(self) -> dict:
        """A copy of everything the dialog's undo needs. The picture, outside and homography are shared, not copied,
        so undoing a "Find again" brings the old picture back too."""
        return {
            "walls": copy.deepcopy(self.walls), "openings": copy.deepcopy(self.openings),
            "rooms": copy.deepcopy(self.rooms), "excluded": copy.deepcopy(self.excluded),
            "notes": copy.deepcopy(self.notes), "scale": self.scale, "thickness": self.thickness,
            "origin_px": self.origin_px, "picture": self.picture, "outside": self.outside,
            "homography": self.homography, "hidden": copy.deepcopy(self.hidden),
        }

    def set_state(self, state: dict) -> None:
        self.walls = copy.deepcopy(state["walls"])
        self.openings = copy.deepcopy(state["openings"])
        self.rooms = copy.deepcopy(state["rooms"])
        self.excluded = copy.deepcopy(state["excluded"])
        self.notes = copy.deepcopy(state["notes"])
        self.scale = state["scale"]
        self.thickness = state["thickness"]
        self.origin_px = state["origin_px"]
        self.picture = state["picture"]
        self.outside = state["outside"]
        self.homography = state["homography"]
        self.hidden = copy.deepcopy(state["hidden"])


def flip_door_swing(opening: Opening) -> int:
    """Flip a door's swing side (+1 <-> -1, In <-> Out) and return the new ``swing`` value."""
    if opening.kind != "door":
        raise ValueError("Only a door can have its swing flipped.")
    opening.swing = -1 if opening.swing >= 0 else 1
    return opening.swing


def flip_door_hinge(opening: Opening) -> int:
    """Flip a door's hinge end (0 <-> 1, Left <-> Right along wall) and return the new ``hinge`` value."""
    if opening.kind != "door":
        raise ValueError("Only a door can have its hinge flipped.")
    opening.hinge = 0 if opening.hinge else 1
    return opening.hinge


def _room_on_opening_side(plan: Plan, op: Opening, sign_px: int) -> Room | None:
    """The room immediately on side ``sign_px`` (-1 or +1) of ``op`` in straightened-picture pixels, or None."""
    mx = 0.5 * (op.x0 + op.x1)
    my = 0.5 * (op.y0 + op.y1)
    half_t = 0.5 * op.thickness
    probes = (
        half_t + max(1.0, 0.25 * op.thickness),
        half_t + max(2.0, op.thickness),
    )
    for d in probes:
        pt = Point(mx, my + sign_px * d) if op.horizontal else Point(mx + sign_px * d, my)
        hits = [r for r in plan.rooms if r.polygon.covers(pt)]
        if hits:
            return max(hits, key=lambda r: r.polygon.area)
    return None


def _opening_side_is_outside(plan: Plan, op: Opening, sign_px: int) -> bool:
    """True when probing outward from ``op`` in direction ``sign_px`` lands in ``plan.outside`` (or off-image)."""
    if plan.outside is None:
        return False
    h, w = plan.outside.shape
    mx = 0.5 * (op.x0 + op.x1)
    my = 0.5 * (op.y0 + op.y1)
    d = 0.5 * op.thickness + max(2.0, 1.5 * max(plan.thickness, op.thickness, 1.0))
    px = int(round(mx)) if op.horizontal else int(round(mx + sign_px * d))
    py = int(round(my + sign_px * d)) if op.horizontal else int(round(my))
    if px < 0 or px >= w or py < 0 or py >= h:
        return True
    return bool(plan.outside[py, px])


def default_door_swing_sign_px(plan: Plan, op: Opening) -> int:
    """Choose the default side of ``op`` (-1 or +1 in picture pixels) that the door swings into.

    Swings into the room (away from outside); for inner doors between two rooms, swings into the larger room.
    """
    r_neg = _room_on_opening_side(plan, op, -1)
    r_pos = _room_on_opening_side(plan, op, +1)

    if r_neg is not None and r_pos is None:
        return -1
    if r_pos is not None and r_neg is None:
        return +1
    if r_neg is not None and r_pos is not None:
        if op.exterior:
            out_neg = _opening_side_is_outside(plan, op, -1)
            out_pos = _opening_side_is_outside(plan, op, +1)
            if out_neg != out_pos:
                return +1 if out_neg else -1
        return +1 if plan.room_area_m2(r_pos) > plan.room_area_m2(r_neg) else -1

    # Fallback when no rooms are adjacent (e.g. partial plans without rooms): stay away from outside.
    out_neg = _opening_side_is_outside(plan, op, -1)
    out_pos = _opening_side_is_outside(plan, op, +1)
    if out_neg != out_pos:
        return +1 if out_neg else -1
    return -1 if op.horizontal else +1


def door_swing_sign_px(plan: Plan, op: Opening) -> int:
    """Effective door swing side (-1 or +1 in picture pixels), applying ``op.swing`` (+1 default, -1 flipped) to the
    side fixed when the user flipped the door, or else to the default one."""
    base = op.base or default_door_swing_sign_px(plan, op)
    return base if op.swing >= 0 else -base
