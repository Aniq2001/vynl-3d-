"""Terrain platforms that stay editable (pure: no window), used by ui/terrain_platform_part.py.

A platform is a level pad cut and filled into a terrain: inside its outline the ground is flat at its level; round it a
skirt *skirt* metres wide slopes smoothly from the pad back to the ground as it was. Unlike Stamp (sandbox.stamp), the
platform is remembered: its outline, level and skirt can be changed later, and taking it away gives the ground back.

How: the terrain keeps its **base**, the ground as it was before any of its platforms, but only where they reach
(their outlines grown by their skirts): a list of points. Whenever a platform changes, the ground there is laid again
from the base and every platform of the terrain is pressed into it in turn, so a platform can be reshaped any number of
times and the ground never wears out. Something else that shapes the ground inside a platform's reach (Smoove) is
lost at the next change of that platform; outside it everything stays.

Everything is in the terrain model's own coordinates (its parts' vertices): a terrain that is moved takes its
platforms with it.

The record, kept in ``project.panel_data["terrain_platforms"]`` (undone with everything else) and copied to
``project.extra_doc["terrain_platforms"]`` (a top-level key of project.json, read back when the file opens)::

    {"platforms": [{"id": 1, "terrain": 7, "outline": [[x, y], ...], "level": z, "skirt": 1.0}, ...],
     "bases": {"7": [[x, y, z], ...]}}
"""
from __future__ import annotations

import math
import re

import numpy as np

KEY = "terrain_platforms"
DEFAULT_SKIRT = 1.0  # m
MIN_SKIRT = 0.1  # m: a level pad needs some room to meet the ground (a terrain has one height at each place)
MAX_SKIRT = 500.0
MIN_AREA = 0.01  # m²
EPS = 1e-4  # m: the reach grown this much, so its own ring points count as inside it
DIGITS = 5  # the record's numbers are rounded to this many decimals (0.01 mm)


# ---------------------------------------------------------------------------------------------- the record
def _num(v, lo=-1e9, hi=1e9):
    try:
        x = float(v)
    except (TypeError, ValueError, OverflowError):
        return None
    return x if math.isfinite(x) and lo <= x <= hi else None


def _round(v) -> float:
    return round(float(v), DIGITS)


def polygon(outline):
    """The outline (plan points) as a valid shapely polygon turning counter-clockwise, or None."""
    from shapely.geometry import Polygon
    from shapely.geometry.polygon import orient

    try:
        P = np.asarray(outline, float).reshape(-1, 2)
    except (TypeError, ValueError):
        return None
    if len(P) >= 2 and np.allclose(P[0], P[-1]):
        P = P[:-1]
    if len(P) < 3 or not np.isfinite(P).all():
        return None
    poly = Polygon(P)
    if not poly.is_valid or poly.area < MIN_AREA:
        return None
    return orient(poly, 1.0)


def outline_of(poly) -> list:
    """[[x, y], ...] of a polygon's outer ring (counter-clockwise, no repeated first point, straight runs kept)."""
    from shapely.geometry.polygon import orient

    ring = np.asarray(orient(poly, 1.0).exterior.coords, float)[:-1, :2]
    keep = []
    n = len(ring)
    for i in range(n):  # corners where the outline turns (drawn shapes repeat points along straight sides)
        a, b, c = ring[i - 1], ring[i], ring[(i + 1) % n]
        cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        if abs(cross) > 1e-9 * max(1.0, np.linalg.norm(b - a) * np.linalg.norm(c - b)) and np.linalg.norm(b - a) > 1e-6:
            keep.append(b)
    ring = np.array(keep) if len(keep) >= 3 else ring
    return [[_round(x), _round(y)] for x, y in ring]


def make(pid: int, terrain: int, outline, level: float, skirt: float = DEFAULT_SKIRT) -> dict | None:
    """A platform record, or None when the outline has no area or crosses itself."""
    poly = polygon(outline)
    lv, sk = _num(level), _num(skirt)
    if poly is None or lv is None or sk is None:
        return None
    return {"id": int(pid), "terrain": int(terrain), "outline": outline_of(poly), "level": _round(lv),
            "skirt": _round(min(MAX_SKIRT, max(MIN_SKIRT, sk)))}


def clean_platform(raw) -> dict | None:
    """A platform record from a file: only what is understood, None when it is no platform."""
    if not isinstance(raw, dict):
        return None
    pid, mid = raw.get("id"), raw.get("terrain")
    if isinstance(pid, bool) or isinstance(mid, bool) or not isinstance(pid, int) or not isinstance(mid, int):
        return None
    if pid <= 0 or mid < 0:
        return None
    return make(pid, mid, raw.get("outline"), raw.get("level"), raw.get("skirt", DEFAULT_SKIRT))


def _clean_points(raw) -> list:
    if not isinstance(raw, list):
        return []
    try:
        P = np.asarray(raw, float).reshape(-1, 3)
    except (TypeError, ValueError):  # a damaged point: the others are kept
        P = np.array([q for row in raw if isinstance(row, (list, tuple)) and len(row) == 3
                      and None not in (q := [_num(v) for v in row])], float).reshape(-1, 3)
    P = P[np.isfinite(P).all(axis=1)]
    return [[_round(x), _round(y), _round(z)] for x, y, z in P]


def clean_store(raw) -> dict:
    """The whole record from a file (or from anywhere): platforms with unique ids, bases of their terrains only."""
    raw = raw if isinstance(raw, dict) else {}
    seen, plats = set(), []
    for p in raw.get("platforms") if isinstance(raw.get("platforms"), list) else ():
        p = clean_platform(p)
        if p is not None and p["id"] not in seen:
            seen.add(p["id"])
            plats.append(p)
    terrains = {str(p["terrain"]) for p in plats}
    bases = raw.get("bases") if isinstance(raw.get("bases"), dict) else {}
    bases = {str(k): pts for k, v in bases.items() if str(k) in terrains and (pts := _clean_points(v))}
    return {"platforms": plats, "bases": bases} if plats else {}


def platforms_on(st: dict, mid: int) -> list:
    """The platforms of terrain *mid*, in the order they are pressed in."""
    return [p for p in (st or {}).get("platforms", ()) if p["terrain"] == int(mid)]


def find(st: dict, pid) -> dict | None:
    return next((p for p in (st or {}).get("platforms", ()) if p["id"] == pid), None)


def next_id(st: dict) -> int:
    return 1 + max((p["id"] for p in (st or {}).get("platforms", ())), default=0)


def base_of(st: dict, mid: int) -> np.ndarray:
    pts = (st or {}).get("bases", {}).get(str(int(mid)))
    return np.asarray(pts, float).reshape(-1, 3) if pts else np.zeros((0, 3))


def with_terrain(st: dict, mid: int, platforms: list, base) -> dict:
    """The record with terrain *mid*'s platforms and base replaced (a new dict: the old one stays for undo)."""
    st = st or {}
    mid = int(mid)
    plats = [p for p in st.get("platforms", ()) if p["terrain"] != mid] + [dict(p) for p in platforms]
    bases = {k: v for k, v in st.get("bases", {}).items() if k != str(mid)}
    pts = _clean_points(np.asarray(base, float).tolist()) if platforms and base is not None and len(base) else []
    if pts:
        bases[str(mid)] = pts
    return {"platforms": plats, "bases": bases} if plats else {}


def tidy(st: dict, terrain_ids) -> dict:
    """Platforms of terrains that are gone are forgotten (a new terrain could get the number of a deleted one)."""
    live = {int(i) for i in terrain_ids}
    plats = [p for p in (st or {}).get("platforms", ()) if p["terrain"] in live]
    if len(plats) == len((st or {}).get("platforms", ())):
        return st or {}
    bases = {k: v for k, v in st.get("bases", {}).items() if int(k) in {p["terrain"] for p in plats}}
    return {"platforms": plats, "bases": bases} if plats else {}


# ---------------------------------------------------------------------------------------------- kept in the project
def adopt(prj) -> None:
    """Once per opened design: the platforms read from the file (extra_doc) become the live record (panel_data). No
    undo step: this is what the file holds."""
    if getattr(prj, "_tp_adopted", False):
        return
    try:
        prj._tp_adopted = True
    except AttributeError:
        return
    pd = getattr(prj, "panel_data", None) or {}
    raw = (getattr(prj, "extra_doc", None) or {}).get(KEY)
    if KEY in pd or raw is None:
        return
    st = clean_store(raw)
    if st:
        prj.panel_data = {**pd, KEY: st}


def get(prj) -> dict:
    """The live record ({} when the design has no platforms)."""
    adopt(prj)
    return (getattr(prj, "panel_data", None) or {}).get(KEY) or {}


def sync_saved(prj) -> None:
    """Copy the live record to the key the file keeps (after each change, undo and redo)."""
    extra = getattr(prj, "extra_doc", None)
    if extra is None:
        return
    st = (getattr(prj, "panel_data", None) or {}).get(KEY)
    if st:
        if extra.get(KEY) is not st:
            prj.extra_doc = {**extra, KEY: st}
    elif KEY in extra:
        prj.extra_doc = {k: v for k, v in extra.items() if k != KEY}


def put(prj, st: dict, checkpoint: bool = True) -> bool:
    """Replace the live record (one undo step unless *checkpoint* is False); False when nothing changed."""
    from . import panel_data

    adopt(prj)
    done = panel_data.put(prj, checkpoint=checkpoint, **{KEY: st or None})
    sync_saved(prj)
    return done


# ---------------------------------------------------------------------------------------------- typed values
_TYPED = re.compile(r"^\s*([-+]?\d+(?:[.,]\d*)?|[-+]?[.,]\d+)\s*(mm|cm|m)?\s*(o|off|offset|s|skirt)?\s*$", re.I)
_SCALE = {"mm": 0.001, "cm": 0.01, "m": 1.0, None: 1.0}


def parse_typed(text) -> dict:
    """{"level": z} and/or {"skirt": m} from what was typed: ``3`` a level, ``2o`` a skirt, ``3 2o`` (or ``3;2o``)
    both. {} when it is neither."""
    out = {}
    for word in re.split(r"[;\s]+(?=[-+]?[\d.,])", str(text).strip()):
        if not word.strip():
            continue
        m = _TYPED.match(word)
        if m is None:
            return {}
        v = float(m.group(1).replace(",", ".")) * _SCALE[(m.group(2) or "").lower() or None]
        if m.group(3):
            if v < 0:
                return {}
            out["skirt"] = max(MIN_SKIRT, min(MAX_SKIRT, v))
        else:
            out["level"] = v
    return out


# ---------------------------------------------------------------------------------------------- the ground
def _prune(V, F):
    """Points no triangle uses are dropped."""
    F = np.asarray(F, np.int64).reshape(-1, 3)
    if not len(F):
        return np.zeros((0, 3)), F
    used = np.unique(F)
    new = np.full(len(V), -1, np.int64)
    new[used] = np.arange(len(used))
    return np.asarray(V, float)[used], new[F]


def _height_fn(V, F):
    """f(xy) -> the ground's heights at plan points (NaN off it), the interpolator made once."""
    from matplotlib.tri import LinearTriInterpolator, Triangulation

    V = np.asarray(V, float)
    F = np.asarray(F, np.int64).reshape(-1, 3)
    if not len(F):
        return lambda xy: np.full(len(np.atleast_2d(xy)), np.nan)
    interp = LinearTriInterpolator(Triangulation(V[:, 0], V[:, 1], F), V[:, 2])

    def f(xy):
        xy = np.atleast_2d(np.asarray(xy, float))
        if not len(xy):
            return np.zeros(0)
        return np.ma.filled(interp(xy[:, 0], xy[:, 1]).astype(float), np.nan)

    return f


def mesh_step(V, F) -> float:
    """How finely rings are laid on this ground: its usual edge, kept between 0.25 m and 1 m."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64).reshape(-1, 3)
    if not len(F):
        return 1.0
    T = V[F[: 20000]][:, :, :2]
    e = np.linalg.norm(T - np.roll(T, 1, axis=1), axis=2).ravel()
    e = e[e > 1e-9]
    return float(np.clip(np.median(e) if len(e) else 1.0, 0.25, 1.0))


def reach(rec: dict):
    """The plan area a platform changes: its outline grown by its skirt (rounded round outward corners)."""
    poly = polygon(rec["outline"])
    return poly.buffer(float(rec["skirt"]), quad_segs=4)


def region(recs):
    """Where any of *recs* reach (grown by EPS), or None."""
    import shapely

    shapes = [reach(p) for p in recs]
    shapes = [s for s in shapes if s is not None and not s.is_empty]
    return shapely.unary_union(shapes).buffer(EPS) if shapes else None


def _rings(geom) -> list:
    out = []
    for g in getattr(geom, "geoms", [geom]):
        if g.is_empty:
            continue
        out.append(np.asarray(g.exterior.coords, float)[:, :2])
        out += [np.asarray(r.coords, float)[:, :2] for r in g.interiors]
    return out


def _triangulate(P, keep):
    from .sandbox import triangulate

    P2, F2 = triangulate(P, keep)
    return _prune(P2, F2)


def apply_platform(V, F, rec: dict, step: float = 1.0):
    """(V, F): the ground with one platform pressed in: level at its level inside its outline; round it, within its
    skirt, a smooth slope (eased at both ends) from the pad's edge to the ground as it was. Outside, untouched."""
    import shapely

    from .sandbox import densify

    V = np.asarray(V, float)
    F = np.asarray(F, np.int64).reshape(-1, 3)
    pad = polygon(rec["outline"])
    if pad is None or not len(F):
        return V, F
    z, skirt = float(rec["level"]), float(rec["skirt"])
    outer = pad.buffer(skirt, quad_segs=4)
    old = _height_fn(V, F)

    def blend(P):  # heights in the skirt: level at the pad, the old ground at the skirt's outer edge
        d = shapely.distance(pad.boundary, shapely.points(P[:, :2]))
        t = np.clip(d / skirt, 0.0, 1.0)
        s = t * t * (3.0 - 2.0 * t)
        return z + (P[:, 2] - z) * s

    pts = []
    for ring in _rings(pad):  # the pad's edge first: a point there wins over the old ground's
        R = densify(ring, step)
        pts.append(np.column_stack([R, np.full(len(R), z)]))
    rings = max(1, int(math.ceil(skirt / step)))
    for k in range(1, rings):  # rings across the skirt, so it slopes evenly whatever the ground's triangles
        for ring in _rings(pad.buffer(skirt * k / rings, quad_segs=4)):
            R = densify(ring, step)
            h = old(R)
            ok = np.isfinite(h)
            B = np.column_stack([R[ok], h[ok]])
            if len(B):
                B[:, 2] = blend(B)
                pts.append(B)
    for ring in _rings(outer):
        R = densify(ring, step)
        h = old(R)
        ok = np.isfinite(h)
        pts.append(np.column_stack([R[ok], h[ok]]))
    in_pad = shapely.contains_xy(pad, V[:, 0], V[:, 1])
    in_outer = shapely.contains_xy(outer, V[:, 0], V[:, 1])
    W = V.copy()
    W[in_pad, 2] = z
    band = in_outer & ~in_pad
    if band.any():
        W[band, 2] = blend(W[band])
    pts.append(W)
    P = np.vstack(pts)
    P = P[np.isfinite(P).all(axis=1)]
    V2, F2 = _triangulate(P, lambda c: np.isfinite(old(c[:, :2])))
    V2[shapely.contains_xy(pad, V2[:, 0], V2[:, 1]), 2] = z  # inside the outline every point is level
    return V2, F2


def restore(V, F, area, base):
    """(V, F): the ground with *area* (where the platforms reached) laid again from *base*, the points of the ground
    as it was there. The terrain keeps its outline."""
    import shapely

    V = np.asarray(V, float)
    F = np.asarray(F, np.int64).reshape(-1, 3)
    base = np.asarray(base, float).reshape(-1, 3)
    if area is None or not len(base) or not len(F):
        return V, F
    on = _height_fn(V, F)
    outside = ~shapely.contains_xy(area, V[:, 0], V[:, 1])
    return _triangulate(np.vstack([base, V[outside]]), lambda c: np.isfinite(on(c[:, :2])))


def base_points(V, F, area, step: float = 1.0) -> np.ndarray:
    """The points of ground (V, F) inside *area*, and along its edge: what restore needs to lay it again."""
    import shapely

    from .sandbox import densify

    V = np.asarray(V, float)
    if area is None or not len(V):
        return np.zeros((0, 3))
    h = _height_fn(V, F)
    pts = [V[shapely.contains_xy(area, V[:, 0], V[:, 1])]]
    for ring in _rings(area):
        R = densify(ring, step)
        z = h(R)
        ok = np.isfinite(z)
        pts.append(np.column_stack([R[ok], z[ok]]))
    return np.vstack(pts)


def rebuild(V, F, old: list, base, new: list, step: float | None = None):
    """(V, F, base): the ground after its platforms change from *old* to *new*. *base*: the points of the ground
    without platforms where *old* reached (empty for a terrain that had none). The new base covers where *new*
    reaches (empty when no platform is left)."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64).reshape(-1, 3)
    step = mesh_step(V, F) if step is None else float(step)
    if old:
        V, F = restore(V, F, region(old), base)
    if not new:
        return V, F, np.zeros((0, 3))
    nb = base_points(V, F, region(new), step)
    for p in new:
        V, F = apply_platform(V, F, p, step)
    return V, F, nb


# ---------------------------------------------------------------------------------------------- handles
def corners(rec: dict) -> np.ndarray:
    return np.asarray(rec["outline"], float).reshape(-1, 2)


def middle(rec: dict) -> np.ndarray:
    """The plan point the level handle stands on: inside the outline (its centroid, or a point surely in it)."""
    poly = polygon(rec["outline"])
    c = poly.centroid
    if not poly.contains(c):
        c = poly.representative_point()
    return np.array([c.x, c.y])


def stem(rec: dict) -> float:
    """How tall the level handle stands over the pad."""
    poly = polygon(rec["outline"])
    x0, y0, x1, y1 = poly.bounds
    return float(np.clip(0.2 * max(x1 - x0, y1 - y0), 1.0, 6.0))


def changed(rec: dict, outline=None, level=None, skirt=None) -> dict | None:
    """The platform with another outline, level or skirt; None when the outline would cross itself."""
    return make(rec["id"], rec["terrain"], rec["outline"] if outline is None else outline,
                rec["level"] if level is None else level, rec["skirt"] if skirt is None else skirt)


def corner_moved(rec: dict, i: int, xy) -> dict | None:
    """The platform with corner *i* at plan point *xy*; None when the outline would cross itself or lose a corner
    (dragged onto another, or into line with its neighbours: the handles keep their numbers through a drag)."""
    C = corners(rec).copy()
    C[int(i) % len(C)] = np.asarray(xy, float)[:2]
    new = changed(rec, outline=C)
    return new if new is not None and len(new["outline"]) == len(C) else None
