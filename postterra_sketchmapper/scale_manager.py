"""Scale Manager sums: scale what is selected to typed sizes (ui/scale_manager_part.py is the window).

The box is the selection's box along its own walls (stretch.pose_angle: a turned building gets a box along its walls,
not the map's north), in that box's own axes: width along red (x), depth along green (y), height along blue (z).
Values are typed as sizes (in the project's display unit: metres, cm, mm, feet or feet and inches), as factors (2 = twice as big) or as percents (50 = half), each axis on its own or
kept in proportion. The pivot stays still: a point of the box (a *key* of -1 / 0 / 1 along x, y, z: a corner, the
middle of a side, the centre, at the bottom, middle or top) or any point picked in the view.

Nothing here knows about the window.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from . import cad
from . import stretch as sg
from . import units

MODES = ("size", "factor", "percent")
MODE_LABELS = {"size": "Sizes (m)", "factor": "Factor", "percent": "Percent"}
AXES = ("Width", "Depth", "Height")
LEVELS = {"bottom": -1, "middle": 0, "top": 1}
FLAT = 1e-6  # m: a box this thin along an axis has no size there (a flat thing keeps it)
MIN_FACTOR = 1e-3  # no axis gets smaller than this: the thing would be gone
MAX_FACTOR = 1e4


@dataclass(frozen=True)
class Box:
    """The selection's box: *lo* and *hi* in its own axes, turned *turn* degrees about the upright from the world's."""
    lo: np.ndarray
    hi: np.ndarray
    turn: float = 0.0

    @property
    def sizes(self) -> np.ndarray:
        return np.asarray(self.hi, float) - np.asarray(self.lo, float)

    def to_world(self, p) -> np.ndarray:
        p = np.asarray(p, float).reshape(3)
        return sg.turned(self.turn)[:3, :3] @ p if self.turn else p.copy()

    def to_local(self, p) -> np.ndarray:
        p = np.asarray(p, float).reshape(3)
        return sg.turned(-self.turn)[:3, :3] @ p if self.turn else p.copy()

    def point(self, key) -> np.ndarray:
        """The box point *key* (-1 / 0 / 1 along x, y, z), in the box's own axes."""
        return sg.grip_at(self.lo, self.hi, key)


def selection_box(prj, bids, mids) -> Box | None:
    """The box of what may be scaled (locked things left out), or None when nothing can be."""
    bids = {int(i) for i in (bids or ())} & {b.id for b in prj.buildings}
    mids = {int(i) for i in (mids or ())} & {m.id for m in prj.models}
    lb, lm = prj.locked_items()
    bids, mids = bids - lb, mids - lm
    if not bids and not mids:
        return None
    pose = prj.item_pose(sorted(bids), sorted(mids), holes=False)
    turn = sg.pose_angle(prj, pose)
    bounds = prj._pose_bounds(pose, turn)
    if bounds is None:
        return None
    return Box(np.asarray(bounds[0], float), np.asarray(bounds[1], float), float(turn))


UNIT_SHORT = {"m": "m", "cm": "cm", "mm": "mm", "ft": "ft", "ft_in": "ft-in"}
_UNIT_CHARS = re.compile(r"[a-zA-Z'\"]")


def unit_of(prj) -> str:
    """The project's display unit (units.py), metres when it has none."""
    return units.normalize_unit(getattr(prj, "display_unit", units.DEFAULT_UNIT))


def length_text(metres: float, unit: str = "m") -> str:
    """A size for a label: 10.000 m, 1000.0 cm, 32.808 ft, 32'-9 3/4"."""
    unit = units.normalize_unit(unit)
    if unit in ("m", "ft"):
        return units.format_length(metres, unit, decimals=3)
    return units.format_length(metres, unit)


def _strip(text: str) -> str:
    text = text.rstrip("0").rstrip(".") if "." in text else text
    return "0" if text in ("-0", "") else text


def fmt(value: float, mode: str, unit: str = "m") -> str:
    """How a value reads in its field: a size in *unit* without its unit (10.25 m -> 10.25, 33.629 ft; feet and
    inches as 33'-7 3/4"), a factor (1.5) or a percent (150)."""
    v = float(value)
    if mode == "percent":
        return _strip(f"{v:.2f}")
    if mode == "factor":
        return _strip(f"{v:.4f}")
    unit = units.normalize_unit(unit)
    if unit == "ft_in":
        return units.format_length(v, "ft_in")
    decimals = {"cm": 1, "mm": 0}.get(unit, 3)
    return _strip(f"{units.to_unit(v, unit):.{decimals}f}")


def parse(text: str, mode: str, unit: str = "m") -> float:
    """A typed value: a size (a bare number is in *unit*; 10m, 350cm, 30', 10'6" say their own), a number for a
    factor, a number or 150% for a percent. Sizes come back in metres. Raises ValueError with a line to show."""
    raw = str(text or "").strip().replace(",", ".")
    if mode == "size":
        if _UNIT_CHARS.search(raw):
            return float(cad.parse_length(raw))
        try:
            v = float(raw)
        except ValueError:
            return float(cad.parse_length(raw))  # its own message: "Type a distance like 5 or 2.5m"
        if not np.isfinite(v):
            raise ValueError(f"Can't read \"{text}\"")
        return float(units.from_unit(v, unit))
    raw = raw.removesuffix("%").strip() if mode == "percent" else raw.lstrip("x×").strip()
    try:
        v = float(raw)
    except ValueError:
        what = "a percent like 150" if mode == "percent" else "a factor like 2 or 0.5"
        raise ValueError(f"Can't read \"{text}\": type {what}") from None
    if not np.isfinite(v):
        raise ValueError(f"Can't read \"{text}\"")
    return v


def shown(sizes, mode: str) -> list:
    """What the fields show for a box of *sizes* before anything is typed: its sizes, factor 1 or 100 %."""
    if mode == "size":
        return [float(s) for s in sizes]
    return [1.0 if mode == "factor" else 100.0] * 3


def convert(values, sizes, old: str, new: str) -> list:
    """Typed *values* in mode *old* as they read in mode *new* (the same scale)."""
    f = to_factors(values, sizes, old, check=False)
    return [float(f[i] * sizes[i]) if new == "size" else float(f[i] * (100.0 if new == "percent" else 1.0))
            for i in range(3)]


def in_proportion(values, sizes, axis: int, mode: str) -> list:
    """With the lock on: the other two fields follow field *axis* (all three get its factor)."""
    values = [float(v) for v in values]
    f = to_factors(values, sizes, mode, check=False)[axis]
    out = list(values)
    for i in range(3):
        if i == axis:
            continue
        if mode == "size":
            out[i] = float(sizes[i] * f) if sizes[i] > FLAT else float(sizes[i])
        else:
            out[i] = float(f * (100.0 if mode == "percent" else 1.0))
    return out


def to_factors(values, sizes, mode: str, check: bool = True) -> np.ndarray:
    """(fx, fy, fz) from the three fields. A flat axis (no size) keeps factor 1. With *check*, raises ValueError for a
    value that would turn a thing inside out, make it vanish or blow it up."""
    v = np.asarray([float(x) for x in values], float)
    sizes = np.asarray(sizes, float)
    if mode == "size":
        f = np.where(sizes > FLAT, v / np.where(sizes > FLAT, sizes, 1.0), 1.0)
    elif mode == "percent":
        f = v / 100.0
    elif mode == "factor":
        f = v.copy()
    else:
        raise ValueError(f"Unknown way to type sizes: {mode}")
    if check:
        for i in range(3):
            if mode == "size" and sizes[i] <= FLAT and abs(v[i] - sizes[i]) > 1e-9:
                raise ValueError(f"It has no {AXES[i].lower()} to scale (it is flat that way)")
            if not np.isfinite(f[i]) or f[i] <= 0:
                raise ValueError(f"{AXES[i]} must be more than 0 (Flip mirrors things)")
            if f[i] < MIN_FACTOR:
                raise ValueError(f"{AXES[i]} is too small: it would all but vanish")
            if f[i] > MAX_FACTOR:
                raise ValueError(f"{AXES[i]} is too big")
    return f


def pivot_key(cell: tuple, level: str) -> tuple:
    """The box point of a plan cell (-1 / 0 / 1 along x and y) at a level ("bottom", "middle", "top")."""
    return int(cell[0]), int(cell[1]), LEVELS[level]


def describe_pivot(key=None, point=None) -> str:
    """A short name of the pivot: "centre", "bottom, front left corner", "picked point (1.00, 2.00, 0.00)"."""
    if point is not None:
        p = np.asarray(point, float)
        return f"picked point ({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f})"
    x, y, z = key
    if (x, y, z) == (0, 0, 0):
        return "centre"
    level = {-1: "bottom", 0: "middle", 1: "top"}[z]
    side_y = {-1: "front", 0: "", 1: "back"}[y]
    side_x = {-1: "left", 0: "", 1: "right"}[x]
    if x and y:
        where = f"{side_y} {side_x} corner"
    elif x or y:
        where = f"{side_y or side_x} middle"
    else:
        where = "middle"
    return f"{level}, {where}"


def apply(prj, bids, mids, box: Box, f, pivot_local) -> Box | None:
    """Scale by *f* (along the box's own axes) about *pivot_local* (in those axes): one undo step. Returns the new box
    (None when nothing could be scaled, e.g. all on locked layers)."""
    f = np.asarray(f, float).reshape(3)
    if np.allclose(f, 1.0, atol=1e-12):
        return box
    a = np.asarray(pivot_local, float).reshape(3)
    sg.stretch_items(prj, list(bids), list(mids), f, a, checkpoint=True, turn=box.turn)
    return selection_box(prj, bids, mids)


def scaled_box(box: Box, f, pivot_local) -> Box:
    """Where the box goes when scaled by *f* about *pivot_local* (no project needed)."""
    f, a = np.asarray(f, float).reshape(3), np.asarray(pivot_local, float).reshape(3)
    lo, hi = a + f * (np.asarray(box.lo) - a), a + f * (np.asarray(box.hi) - a)
    return Box(np.minimum(lo, hi), np.maximum(lo, hi), box.turn)


def stretch_matrix(box: Box, f, pivot_local) -> np.ndarray:
    """The 4x4 world transform of a scale by *f* along the box's axes about *pivot_local* (as stretch_items makes)."""
    m = sg.matrix(np.asarray(f, float).reshape(3), np.asarray(pivot_local, float).reshape(3))
    return sg.turned(box.turn) @ m @ sg.turned(-box.turn) if box.turn else m


def box_lines(box: Box) -> tuple:
    """(8 world corners, VTK line cells) of the box's 12 edges."""
    lo, hi = np.asarray(box.lo, float), np.asarray(box.hi, float)
    corners = np.array([box.to_world([(lo, hi)[i][0], (lo, hi)[j][1], (lo, hi)[k][2]])
                        for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    edges = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
    return corners, np.concatenate([[2, a, b] for a, b in edges]).astype(np.int64)


GHOST_RING_MAX = 400  # corners of footprints drawn in the ghost at most (more: the box alone)


def ghost_shapes(prj, bids, mids, m) -> tuple:
    """(points, VTK line cells) of the outlines the scaled things would have under world transform *m*: each
    building's footprint at its foot and its top with its corners joined, each model's box. Empty when there is too
    much to draw cheaply."""
    lb, lm = prj.locked_items()
    pts, cells, used = [], [], 0

    def add(P, segs):
        base = sum(len(p) for p in pts)
        pts.append(P)
        cells.extend([2, base + a, base + b] for a, b in segs)

    for b in prj.buildings:
        if b.id not in bids or b.id in lb:
            continue
        rings = [np.asarray(b.polygon.exterior.coords, float)[:-1, :2]]
        rings += [np.asarray(r.coords, float)[:-1, :2] for r in b.polygon.interiors]
        top = max(b.roof_z, b.top_z if b.top_z is not None else b.roof_z)
        for ring in rings:
            n = len(ring)
            used += n
            if used > GHOST_RING_MAX:
                return np.zeros((0, 3)), np.zeros(0, np.int64)
            P = np.vstack([np.column_stack([ring, np.full(n, b.base_z)]), np.column_stack([ring, np.full(n, top)])])
            segs = [(i, (i + 1) % n) for i in range(n)] + [(n + i, n + (i + 1) % n) for i in range(n)]
            segs += [(i, n + i) for i in range(n)]
            add(P, segs)
    for mo in prj.models:
        if mo.id not in mids or mo.id in lm:
            continue
        lo, hi = mo.bounds()
        corners, lines = box_lines(Box(np.asarray(lo, float), np.asarray(hi, float)))
        add(corners, [(int(lines[k + 1]), int(lines[k + 2])) for k in range(0, len(lines), 3)])
    if not pts:
        return np.zeros((0, 3)), np.zeros(0, np.int64)
    P = np.vstack(pts)
    P = (np.column_stack([P, np.ones(len(P))]) @ np.asarray(m, float).T)[:, :3]
    return P, np.asarray(cells, np.int64).ravel()
