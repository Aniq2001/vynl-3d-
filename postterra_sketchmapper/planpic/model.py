"""The floor plan model: walls, doors, windows, rooms and the pixel-to-metre scale.

A :class:`Plan` lives in the pixels of the straightened picture (x to the right, y down) and turns them into metres
(x to the right, y up) only on the way out, so the preview, the edits and the DXF all read one set of numbers.
Walls and openings are straight horizontal or vertical centre lines with a thickness; rooms are never edited by hand,
they are worked out again from the walls (:func:`rooms_from`) after every edit, keeping the names the user typed.
No Qt here: the dialog, the DXF writer and the 3D import all build on this file.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import polylabel

DEFAULT_WALL_M = 0.20  # the typical wall thickness, used to guess the scale when nothing else is known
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
        angles = [math.degrees(math.atan2(dy, dx)) % 180.0 for dx, dy, _ in rows]
        spread = max(min(abs(p - q), 180.0 - abs(p - q)) for p in angles for q in angles)
        if len(rows) >= 2 and spread >= 30.0:
            a = np.array([[dx * dx, dy * dy] for dx, dy, _ in rows])
            m2 = np.array([m * m for _, _, m in rows])
            (u, v), *_ = np.linalg.lstsq(a, m2, rcond=None)
            if u > 0 and v > 0:
                return cls(math.sqrt(u), math.sqrt(v), False)
        return cls(uniform, uniform, False)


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
        out_geom = _mask_polygons(np.asarray(outside, dtype=bool))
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
    def recompute_rooms(self) -> None:
        """Work the rooms out again from the walls. A new room keeps the name of an old room whose label point lies
        in it, the others get the next free "Room N", and a room holding a point the user deleted stays out."""
        new = rooms_from(self.walls, self.openings, self.outside, self.scale)
        new = [r for r in new if not any(r.polygon.covers(Point(p)) for p in self.excluded)]
        old = [(Point(r.label_point()), r.name) for r in self.rooms]
        taken: set[str] = set()
        unnamed = []
        for r in new:
            for pt, name in old:
                if name not in taken and r.polygon.covers(pt):
                    r.name = name
                    taken.add(name)
                    break
            else:
                unnamed.append(r)
        n = 1
        for r in unnamed:
            while f"Room {n}" in taken:
                n += 1
            r.name = f"Room {n}"
            taken.add(r.name)
        self.rooms = new

    # ---- edits
    def add_wall(self, a: tuple, b: tuple, thickness: float | None = None) -> Wall:
        """A wall from *a* to *b*, made horizontal or vertical by the larger extent; the ends are kept."""
        dx, dy = b[0] - a[0], b[1] - a[1]
        if max(abs(dx), abs(dy)) < 1.0:
            raise ValueError("That wall is too short.")
        t = self.thickness if thickness is None else thickness
        if abs(dx) >= abs(dy):
            y = (a[1] + b[1]) / 2.0
            wall = Wall(min(a[0], b[0]), y, max(a[0], b[0]), y, t)
        else:
            x = (a[0] + b[0]) / 2.0
            wall = Wall(x, min(a[1], b[1]), x, max(a[1], b[1]), t)
        self.walls.append(wall)
        self.recompute_rooms()
        return wall

    def add_opening(self, a: tuple, b: tuple, kind: str) -> Opening | None:
        """A door or window along the wall the line a to b crosses, clipped to that wall; None if it crosses none."""
        line = LineString([a, b]) if tuple(a) != tuple(b) else Point(a)
        best, best_d = None, None
        for w in self.walls:
            if not line.intersects(w.polygon().buffer(_OUTSIDE_NEAR_PX)):
                continue
            d = line.distance(LineString([(w.x0, w.y0), (w.x1, w.y1)]))
            if best_d is None or d < best_d:
                best, best_d = w, d
        if best is None:
            return None
        w = best
        if w.horizontal:
            lo, hi = max(min(a[0], b[0]), w.x0), min(max(a[0], b[0]), w.x1)
            op = Opening(kind, lo, w.y0, hi, w.y0, w.thickness, w.exterior)
        else:
            lo, hi = max(min(a[1], b[1]), w.y0), min(max(a[1], b[1]), w.y1)
            op = Opening(kind, w.x0, lo, w.x0, hi, w.thickness, w.exterior)
        if hi - lo < 1e-6:
            return None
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
        """Remove a wall (and the openings on it), an opening, or a room (which then stays out when rooms are
        worked out again)."""
        if isinstance(item, Wall):
            self.walls = [w for w in self.walls if w is not item]
            self.openings = [o for o in self.openings if not self._on_wall(o, item)]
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
        """Flip a door's swing direction (In <-> Out) across the wall normal and return the new swing (+1 or -1)."""
        return flip_door_swing(opening)

    def flip_door_hinge(self, opening: Opening) -> int:
        """Flip a door's hinge end (Left <-> Right along the wall) and return the new hinge (0 or 1)."""
        return flip_door_hinge(opening)

    def flip_door(self, opening_or_idx: Opening | int, *, swing: bool = False, hinge: bool = False) -> Opening:
        """Flip a door's swing and/or hinge end (accepts an :class:`Opening` or its index in ``self.openings``)."""
        op = self.openings[opening_or_idx] if isinstance(opening_or_idx, int) else opening_or_idx
        if op.kind != "door":
            raise ValueError("Only a door can be flipped.")
        if swing:
            flip_door_swing(op)
        if hinge:
            flip_door_hinge(op)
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
            "homography": self.homography,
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
    """Effective door swing side (-1 or +1 in picture pixels), applying ``op.swing`` (+1 default, -1 flipped)."""
    base = default_door_swing_sign_px(plan, op)
    return base if op.swing >= 0 else -base
