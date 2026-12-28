"""Scale with stretch, as SketchUp's Scale grips (docs/superpowers/specs/2026-12-14-scale-stretch-design.md).

The grips of a box: 8 corners, 12 edge middles and 6 face middles, each named by its *key*, -1 / 0 / 1 along red,
green and blue (x, y, z). A face grip stretches its one axis, an edge grip the two axes of its edge, a corner grip all
three together (uniform); Shift turns that round (a face or edge grip keeps proportions, a corner grip stretches the
two plan axes on their own). The grip moves away from its *anchor*: the opposite grip, or with Ctrl the middle. Along
an axis the grip does not move, the anchor is the middle, except up, where it is the bottom: what stands on the
ground stays there.

Nothing here knows about the window (ui/scalegrips.py): grips, factors from a point or a mouse ray, typed values, the
status text, and stretching the project's items (``stretch_items``) or a room in its own axes (``stretch_room``).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace

import numpy as np

MIN_FACTOR = 0.01  # a grip never goes through its anchor: things get this small at most
SQUARE = 0.05  # degrees: turned less than this from the world's axes is square to them
ALIKE = 1.0  # degrees: things turned this much alike get one box along their walls
AXIS_NAMES = ("Red", "Green", "Blue")
_UNIT = re.compile(r"[a-zA-Z'\"′″]")


def _v(p) -> np.ndarray:
    return np.asarray(p, float).reshape(3)


@dataclass(frozen=True)
class Grip:
    key: tuple  # -1, 0 or 1 along x, y, z
    point: np.ndarray

    @property
    def axes(self) -> tuple:
        return grip_axes(self.key)


def grip_axes(key) -> tuple:
    """The axes a grip moves along (x 0, y 1, z 2)."""
    return tuple(i for i, k in enumerate(key) if k)


def default_uniform(key) -> bool:
    """A corner grip keeps proportions; edge and face grips stretch (Shift turns each round)."""
    return len(grip_axes(key)) == 3


def _scaled_axes(key, uniform: bool) -> tuple:
    axes = grip_axes(key)
    return (0, 1) if len(axes) == 3 and not uniform else axes  # a corner with Shift: the plan axes on their own


def grip_at(lo, hi, key) -> np.ndarray:
    lo, hi = _v(lo), _v(hi)
    return (lo + hi) / 2.0 + np.asarray(key, float) * (hi - lo) / 2.0


def grips(lo, hi) -> list:
    """The 26 grips of the box from *lo* to *hi*."""
    return [Grip((i, j, k), grip_at(lo, hi, (i, j, k)))
            for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0)]


def anchor(lo, hi, key, centre: bool = False) -> np.ndarray:
    """What stays still while grip *key* moves: the opposite side along each of its axes (with *centre*, the middle);
    the middle along the others, but the bottom up (things stay on the ground)."""
    lo, hi = _v(lo), _v(hi)
    a = (lo + hi) / 2.0
    for i, k in enumerate(key):
        if k and not centre:
            a[i] = lo[i] if k > 0 else hi[i]
    if not key[2]:
        a[2] = lo[2]
    return a


def factors(lo, hi, key, a, p, uniform: bool | None = None) -> np.ndarray:
    """(fx, fy, fz) that take grip *key* (anchored at *a*) to point *p*."""
    uniform = default_uniform(key) if uniform is None else bool(uniform)
    g, a, p = grip_at(lo, hi, key), _v(a), _v(p)
    axes = list(_scaled_axes(key, uniform))
    f = np.ones(3)
    if uniform:
        ga, pa = (g - a)[axes], (p - a)[axes]
        den = float(ga @ ga)
        f[:] = max(float(pa @ ga) / den, MIN_FACTOR) if den > 1e-12 else 1.0
        return f
    for i in axes:
        den = g[i] - a[i]
        if abs(den) > 1e-12:
            f[i] = max((p[i] - a[i]) / den, MIN_FACTOR)
    return f


def snapped(lo, hi, key, f, step: float, uniform: bool | None = None) -> np.ndarray:
    """With the snap on: the stretched sizes in whole *step*s (the first axis decides when uniform)."""
    f = np.array(f, float)
    if not step:
        return f
    uniform = default_uniform(key) if uniform is None else bool(uniform)
    size = _v(hi) - _v(lo)
    axes = [i for i in _scaled_axes(key, uniform) if size[i] > 1e-9]
    if not axes:
        return f
    if uniform:
        i = axes[0]
        f[:] = max(step, round(f[i] * size[i] / step) * step) / size[i]
        return f
    for i in axes:
        f[i] = max(step, round(f[i] * size[i] / step) * step) / size[i]
    return f


def _closest_on_line(p0, u, o, d):
    """The point of the line p0 + t u nearest the ray o + s d (None when they run side by side)."""
    w0 = p0 - o
    a, b, c = float(u @ u), float(u @ d), float(d @ d)
    den = a * c - b * b
    if den < 1e-12 * max(a * c, 1e-12):
        return None
    t = (b * float(d @ w0) - c * float(u @ w0)) / den
    return p0 + t * u


def _on_plane(p0, n, o, d):
    den = float(d @ n)
    if abs(den) < 1e-9:
        return None
    s = float((p0 - o) @ n) / den
    return o + s * d if s > 0 else None


def grip_point(lo, hi, key, a, o, d, uniform: bool | None = None):
    """Where the mouse ray (*o*, *d*) puts grip *key*: on the line from the anchor through it (uniform), on the line
    along its one axis, or on the plane of its two axes (a corner with Shift: the level plane through it)."""
    uniform = default_uniform(key) if uniform is None else bool(uniform)
    g, a, o, d = grip_at(lo, hi, key), _v(a), _v(o), _v(d)
    axes = _scaled_axes(key, uniform)
    if uniform:
        u = np.zeros(3)
        u[list(axes)] = (g - a)[list(axes)]
        return None if not u.any() else _closest_on_line(g, u, o, d)
    if len(axes) == 1:
        return _closest_on_line(g, np.eye(3)[axes[0]], o, d)
    n = np.eye(3)[next(i for i in range(3) if i not in axes)]
    return _on_plane(g, n, o, d)


def matrix(f, a) -> np.ndarray:
    """The 4x4 stretch by (fx, fy, fz) about point *a*."""
    f, a = _v(f), _v(a)
    m = np.eye(4)
    m[:3, :3] = np.diag(f)
    m[:3, 3] = a - f * a
    return m


def typed(text: str, lo, hi, key, uniform: bool) -> np.ndarray:
    """(fx, fy, fz) from typed text: ``2`` (the grip's axes; all three when uniform), ``2,1.5`` (an edge grip's two
    axes, red before green before blue), ``2,1,1`` (red, green, blue), ``9m`` (the new size along the grip's axis)."""
    from . import cad

    parts = [t.strip() for t in re.split(r"[,;]", str(text).strip()) if t.strip()]
    axes = _scaled_axes(key, uniform)
    size = _v(hi) - _v(lo)
    if not parts or len(parts) > 3:
        raise ValueError("Type a scale factor like 2, or 2,1,1 for red, green and blue")

    def number(t):
        try:
            return float(t)
        except ValueError:
            raise ValueError(f"\"{t}\" is not a scale factor: type a number like 2 or 0.5") from None

    f = np.ones(3)
    if len(parts) == 3:
        f[:] = [number(t) for t in parts]
    elif len(parts) == 2:
        if uniform or len(axes) != 2:
            raise ValueError("Two values are for a grip on an edge (its two axes): type one factor, or three for "
                             "red, green and blue")
        f[list(axes)] = [number(t) for t in parts]
    else:
        t = parts[0]
        if _UNIT.search(t):
            i = next((i for i in axes if size[i] > 1e-9), None)
            if i is None:
                raise ValueError("This has no size along that grip to type")
            k = cad.parse_length(t) / size[i]
        else:
            k = number(t)
        if uniform:
            f[:] = k
        else:
            f[list(axes)] = k
    if not np.isfinite(f).all() or (np.abs(f) < 1e-6).any():
        raise ValueError("The scale factor must be a non-zero number (e.g. 2, 0.5, or -1 to mirror).")
    return f


def describe(f, lo, hi, key, uniform: bool) -> str:
    """The status text, as SketchUp's: "Red scale 1.42 · 8.52 m", "Red scale -1.00 (Mirrored)",
    "Red, Blue scale 0.50, 1.20", "Scale 2.00", "Scale -1.00 (Mirrored)"."""
    f = _v(f)
    if uniform:
        if np.allclose(f, f[0], atol=1e-9):
            suffix = " (Mirrored)" if f[0] < 0 else ""
            return f"Scale {f[0]:.2f}{suffix}"
        names = ", ".join(AXIS_NAMES)
        suffix = " (Mirrored)" if (f < 0).any() else ""
        return f"{names} scale " + ", ".join(f"{v:.2f}" for v in f) + suffix
    axes = _scaled_axes(key, uniform)
    extra = tuple(i for i in range(3) if i not in axes and abs(f[i] - 1.0) > 1e-6)
    if extra:
        axes = tuple(sorted(set(axes) | set(extra)))
    names = ", ".join(AXIS_NAMES[i] for i in axes)
    if len(axes) == 1:
        i = axes[0]
        if f[i] < 0:
            return f"{names} scale {f[i]:.2f} (Mirrored)"
        return f"{names} scale {f[i]:.2f} · {(_v(hi) - _v(lo))[i] * f[i]:.2f} m"
    suffix = " (Mirrored)" if any(f[i] < 0 for i in axes) else ""
    return f"{names} scale " + ", ".join(f"{f[i]:.2f}" for i in axes) + suffix


# ------------------------------------------------------------------ stretching what is in a project
def turned(degrees: float) -> np.ndarray:
    """The 4x4 turn about the upright through the origin: from a box's own axes to the world's."""
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    m = np.eye(4)
    m[:2, :2] = [[c, -s], [s, c]]
    return m


def wall_angle(poly) -> float:
    """The direction (degrees) of a footprint's longest wall; 0 for a round one, whose walls go every way."""
    P = np.asarray(poly.simplify(0.02).exterior.coords, float)[:, :2]
    d = np.diff(P, axis=0)
    long = np.hypot(d[:, 0], d[:, 1])
    if not len(long) or long.max() < 1e-6:
        return 0.0
    a = np.arctan2(d[:, 1], d[:, 0])
    k = int(np.argmax(np.round(long, 3)))
    along = np.abs((np.degrees(a - a[k]) + 45.0) % 90.0 - 45.0) < 5.0  # parallel or square to it
    return math.degrees(float(a[k])) if long[along].sum() >= 0.5 * long.sum() else 0.0


def pose_angle(prj, base) -> float:
    """How far (degrees, -45 to 45) the things of a pose stand turned from the world's axes, so that Scale's box lies
    along their walls. 0 when they are square to the axes, or turned differently from each other."""
    def quarter(a):
        return (float(a) + 45.0) % 90.0 - 45.0

    def yaw(m):
        return quarter(math.degrees(math.atan2(m[1][0], m[0][0])))

    along = base.get("along") or set()  # the doors on a building say nothing about how it stands
    groups = [m for gid, m in base.get("groups", {}).items()
              if not along or prj.group_items(gid)[0] or not prj.group_items(gid)[1] <= along]
    if len(groups) == 1 and abs(yaw(groups[0])) > SQUARE:
        return yaw(groups[0])  # a component turned as a whole: its own axes
    found = [quarter(wall_angle(b.polygon)) for b in base.get("buildings", {}).values()]
    found += [quarter(wall_angle(b.roof.solid.footprint())) for b in base.get("roofs", {}).values()
              if b.roof is not None]
    found += [yaw(m) for i, m in base.get("models", {}).items() if i not in along]
    if not found or any(abs(quarter(a - found[0])) > ALIKE for a in found):
        return 0.0
    return found[0] if abs(found[0]) > SQUARE else 0.0


def stretch_items(prj, bids, mids, f, a, checkpoint: bool = True, base=None, turn: float = 0.0) -> None:
    """Stretch buildings, models and the groups they are in by *f* about *a* (one undo step with *checkpoint*; from
    *base*, Project.item_pose, during a drag). *turn*: along axes turned so many degrees, *a* being on those."""
    m = matrix(f, a)
    if turn:
        m = turned(turn) @ m @ turned(-turn)
    prj._transform_items(bids, mids, lambda _base: m, checkpoint, base)


def room_base(prj, rid: int) -> dict:
    """What a room's stretch starts from during a drag: the rooms, and the doors and windows in its walls."""
    from . import room_ops
    from . import rooms as rm

    room = rm.find(prj.rooms, rid)
    poses = {}
    for gid in room_ops.room_openings(prj, room):
        g = prj.group(gid)
        if g is not None:
            poses[gid] = (room_ops.group_pose(prj, [gid]), np.array(g.matrix, float)[:3, 3].copy())
    return {"rooms": list(prj.rooms), "openings": poses}


def stretch_room(prj, rid: int, f, a_xy, checkpoint: bool = True, base=None):
    """Stretch room *rid* along its own axes by (fu, fv) and its walls' height by fz, keeping its plan point *a_xy*
    (world) still, its floor where it is, and its walls as thick. Doors and windows in its walls move with them
    (their sizes stay). Raises rooms.RoomError, with nothing changed, when it would be too small or run into another
    room on its level. Returns the new room."""
    from shapely.geometry import Polygon

    from . import room_ops
    from . import rooms as rm

    base = base or room_base(prj, rid)
    room = rm.find(base["rooms"], rid)
    room_ops.check_editable(prj, [room], "scale it")
    fu, fv, fz = (float(x) for x in _v(f))
    if min(fu, fv, fz) <= 0:
        raise rm.RoomError("The scale factor must be more than 0.")
    al = np.asarray(room.from_world([tuple(a_xy[:2])])[0], float)
    out = al + (np.asarray(room.outline, float) - al) * (fu, fv)
    new = replace(room, outline=tuple((float(x), float(y)) for x, y in out), height=room.height * fz)
    span = out.max(axis=0) - out.min(axis=0)
    if float(span.min()) - room.thickness < rm.MIN_INSIDE or new.height < 0.3:
        raise rm.RoomError(f"That would make {room.name} too small")
    if float(span.max()) > rm.MAX_SIDE:
        raise rm.RoomError(f"That would make {room.name} too big")
    mine = Polygon(new.world_inside())
    for other in base["rooms"]:
        if other.id != rid and abs(other.base_z - room.base_z) <= rm.LEVEL:
            if mine.intersection(Polygon(other.world_inside())).area > 1e-6:
                raise rm.RoomError(f"That would run into {other.name}")
    if checkpoint:
        prj.checkpoint()
    prj.rooms = [new if r.id == rid else r for r in base["rooms"]]
    for pose, p in base["openings"].values():  # the doors and windows slide with their walls
        q = np.asarray(room.from_world([tuple(p[:2])])[0], float)
        q = np.asarray(room.to_world([tuple(al + (q - al) * (fu, fv))])[0], float)
        room_ops.move_groups(prj, pose, (q[0] - p[0], q[1] - p[1], 0.0))
    return new
