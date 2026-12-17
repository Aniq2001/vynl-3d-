"""Annotations of drawing sheets in the owner's floor-plan style (decision 4) (no Qt).

- Arrowed dimensions: a line with filled arrowheads (not ticks) and its text along it, on the outer side.
- Plan chains: along every side of a plan, beyond everything drawn, a chain stopping at each corner of the
  structure (footprints, opening jambs, cut walls; never frames, sills, planters or door leaves) truly seen from that
  side and not deep behind it (and at every registered chain point, which wins over a wall-face corner next to it),
  plus a total chain beyond it when the side has more than one span and reaches both its extremes (each overall
  length and width shows on one side at least). Their texts never overlap each other, the
  drawing or an extension line: when the usual place is taken they go to the other side of the chain, then to a
  second row with a short leader.
- Labels: building and room labels in red (name, area, L x W for rectangles); door widths in red.
- Level marks on sections and elevations (staggered in columns when close on paper), relative to the scene's floor
  level (scene.floor_level, the same ±0.00 the sheet's note gives); the model's own dimensions where they lie in the
  view plane.
- The trees Auto 3D model makes (scene.is_tree) are drawn but never measured: no chain stops, no level marks.
- Door swings: an open leaf and its quarter arc.

Everything is drawn in view mm into ``ctx.drawing``; the sizes below are paper mm. Nothing here raises on odd input
(an empty scene, a degenerate footprint, a building with no roof): what cannot be drawn is skipped. ``for_plan``,
``for_side`` and ``for_site`` are what the built-in views call at the end of their builds.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from .. import dimension_style
from .. import dimensions as _dims
from ..materials import rgb_of
from . import kinds, linework, section, settings
from . import scene as _scene
from .drawing import CHAR_W, INK, LINE_PITCH, RED, DimInfo, Drawing, Line, Text

# ---- sizes (paper mm) -------------------------------------------------------------------------------------------------
ARROW_LEN = 2.5
ARROW_HALF = 0.6
DIM_TEXT = 2.5
CHAIN_GAP = 8.0  # first chain beyond everything drawn
TOTAL_GAP = 6.0  # total chain beyond the first one
EXT_GAP = 1.5  # extension lines start this far off the corner ...
EXT_OVER = 1.5  # ... and run this far past their chain
MIN_STOP_GAP = 3.0  # stops closer than this along a side are one
MAX_STOPS = 40  # the gap grows until a side has at most this many stops

TEXT_OFF = 0.8  # between a dimension line and its text
TEXT_CLEAR = 1.0  # a text stays centred on its span while its width plus this fits; spans shorter than two
#                   arrowheads plus this have their arrowheads outside, pointing in
PAST_END = 1.0  # between the far end and a text moved past it
TEXT_PAD = 0.1  # round a chain text, kept clear of other texts and lines
TOTAL = -1  # the number of a chain's total among its spans
ROW_GAP = 1.0  # between the first and the second row of chain texts
ROW_SHIFT = 1.0  # steps a second-row text slides along its chain to find room
ANGLE_SNAP = 1.0  # degrees: a dominant direction this close to the paper's axes is the axes
LEVEL_GAP = 6.0  # level marks start this far right of the drawing
LEVEL_LEN = 14.0  # shortest level line (it is made long enough for the longest label)
LEVEL_TRI = (1.0, 1.6)  # their triangle: half width, height
LEVEL_ROOM = DIM_TEXT + 1.0 + 0.6  # closest two levels on paper in one column (labels sit 0.6 above their line)
LEVEL_COL_GAP = 3.0  # between columns of staggered level marks
DOOR_TEXT = 2.0
ARC_STEPS = 16  # a quarter arc as this many straight pieces

# ---- world sizes (m) --------------------------------------------------------------------------------------------------
LEVEL_MERGE = 0.05  # levels this close are one
MAX_LEVELS = 8
DOOR_PROBE = 0.3  # how far each side of a door the footprint is probed for the building's inside
DOOR_REACH = 3.0  # a door is on a plan when its bottom is at most this far below the cut (its own floor)
CLOSE_M = 1.0  # openings narrower than twice this (doorways) are closed when finding what a side sees
CHAIN_POINT_WINS = 0.5  # a corner this close (along the side) to a registered chain point gives way to it
SIMPLIFY = 0.002  # corners this close to the line through their neighbours are none (cut loops along a wall)
GRID = 0.0001  # drawn lines are snapped to this grid before they are joined
RAY_EPS = 0.005  # a corner's ray starts this far out from it
SIL_SHRINK = 0.005  # the closed silhouette is shrunk by this before rays are tested against it
MAX_DEPTH = 10.0  # a stop lies at most this far behind its side's outer edge (deeper ones belong to another side) ...
END_DEPTH = 15.0  # ... a side's two extreme stops (the ends of its total) at most this far, except on the side of each
#                   opposite pair whose extremes lie shallower: there at any depth, so each overall size shows once.
#                   In metres, so a plan lists the same figures at every scale.
NO_SWING = ("door_sliding", "door_shutter", "door_garage")  # drawn as they are, with no swing
CORNER_TURN = 20.0  # degrees: a stop is where the structure's outline turns at least this much
FIXTURES = ("Doors", "Windows", "Balconies", "Outdoor")  # library categories never measured by plan chains
MAX_SHADOW_TRIS = 20000  # an uncut item with more triangles below the cut is taken by its convex hull

_COS_CORNER = math.cos(math.radians(CORNER_TURN))
_SIDES = (((1.0, 0.0), (0.0, 1.0)), ((1.0, 0.0), (0.0, -1.0)),  # top, bottom: (along, out) in the plan's own frame
          ((0.0, 1.0), (1.0, 0.0)), ((0.0, 1.0), (-1.0, 0.0)))  # right, left


def fmt_m(x: float) -> str:
    """A length as the sheet writes it: metres with two decimals, unless the sheet has another unit."""
    return settings.dims().text(x)


# ---- small helpers ----------------------------------------------------------------------------------------------------

def _v2(p) -> np.ndarray:
    return np.asarray(p, float).reshape(2)


def _unit(v) -> np.ndarray | None:
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 and math.isfinite(n) else None


def _rot(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def _text_w(text: str, height: float) -> float:
    return max(len(r) for r in str(text).split("\n")) * CHAR_W * height


def _polys(g) -> list:
    """The non-empty polygons of any geometry (made valid first)."""
    if g is None:
        return []
    try:
        if g.is_empty:
            return []
        if not g.is_valid:
            g = g.buffer(0)
    except Exception:
        return []
    if g.geom_type == "Polygon":
        return [g] if not g.is_empty and g.area > 0 else []
    return [p for p in shapely.get_parts(g) if p.geom_type == "Polygon" and not p.is_empty and p.area > 0]


def _looks_down(ctx) -> bool:
    look = getattr(ctx.proj, "look", None)
    return look is not None and abs(float(np.asarray(look, float).reshape(3)[2])) > 0.99


def _looks_level(ctx) -> bool:
    up = getattr(ctx.proj, "up", None)
    return up is not None and abs(float(np.asarray(up, float).reshape(3)[2])) > 0.99


def _k(ctx) -> float:
    k = getattr(ctx.proj, "k", None)
    return float(k) if k else 1000.0 / float(ctx.scale)


def _view_poly(ctx, poly) -> list:
    """A world XY polygon in view mm (a plan), as valid polygons."""
    out = []
    for p in _polys(poly):
        ext = ctx.to_view(np.asarray(p.exterior.coords, float)[:, :2])
        holes = [ctx.to_view(np.asarray(h.coords, float)[:, :2]) for h in p.interiors]
        out.extend(_polys(Polygon(ext, holes)))
    return out


def swings(item) -> bool:
    """True for a door drawn as a swing on plans (panel, double, glass, arched ...); sliding doors, shutters and
    garage doors keep their own geometry."""
    door = getattr(item, "door", None)
    if not door:
        return False
    design = str(door.get("design", "")) if isinstance(door, dict) else ""
    return design not in NO_SWING


def _text_frame(u) -> tuple:
    """(angle in degrees, along (2,), up (2,)) of a text running along u, turned to read from the bottom or the right."""
    ang = math.degrees(math.atan2(u[1], u[0]))
    if ang > 90.0 + 1e-9:
        ang -= 180.0
    elif ang <= -90.0 + 1e-9:
        ang += 180.0
    th = math.radians(ang)
    return ang, np.array([math.cos(th), math.sin(th)]), np.array([-math.sin(th), math.cos(th)])


# ---- arrowed dimensions -----------------------------------------------------------------------------------------------

def _arrow_pieces(a, b) -> tuple:
    """(line points, [two arrowhead triangles]) of a dimension a -> b, tips on a and b. The arrowheads sit inside
    the span, or outside pointing in (with the line run out under them) on a span shorter than two arrowheads and
    TEXT_CLEAR."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    u = _unit(b - a)
    n = np.array([-u[1], u[0]])
    w = n * ARROW_HALF
    if float(np.linalg.norm(b - a)) < 2 * ARROW_LEN + TEXT_CLEAR:
        line = np.array([a - u * ARROW_LEN, b + u * ARROW_LEN])
        tris = [np.array([a, a - u * ARROW_LEN + w, a - u * ARROW_LEN - w]),
                np.array([b, b + u * ARROW_LEN + w, b + u * ARROW_LEN - w])]
    else:
        line = np.array([a, b])
        tris = [np.array([a, a + u * ARROW_LEN + w, a + u * ARROW_LEN - w]),
                np.array([b, b - u * ARROW_LEN + w, b - u * ARROW_LEN - w])]
    return line, tris


def _other_ends(d, a, b, ends, grow, rgb) -> tuple:
    """(line, filled shapes) of a dimension with ticks, dots or nothing at its ends, or with bigger or smaller arrows."""
    u = _unit(b - a)
    n = np.array([-u[1], u[0]])
    long, half = ARROW_LEN * grow, ARROW_HALF * grow
    if ends == "tick":
        w = (u + n) / math.sqrt(2.0) * long / 2
        for p in (a, b):
            d.line("dim", np.array([p - w, p + w]), rgb=rgb)
        return np.array([a, b]), []
    if ends == "dot":
        t = np.linspace(0.0, 2 * math.pi, 17)[:-1]
        rim = 0.3 * long * np.column_stack([np.cos(t), np.sin(t)])
        return np.array([a, b]), [a + rim, b + rim]
    if ends == "none":
        return np.array([a, b]), []
    out = -1.0 if float(np.linalg.norm(b - a)) < 2 * long + TEXT_CLEAR else 1.0  # no room: from outside
    tris = [np.array([a, a + u * out * long + n * half, a + u * out * long - n * half]),
            np.array([b, b - u * out * long + n * half, b - u * out * long - n * half])]
    return (np.array([a, b]) if out > 0 else np.array([a - u * long, b + u * long])), tris


def arrow_dimension(a, b, out, text, rgb=INK, feet=None, own_text=False, look=None) -> Drawing:
    """A dimension a -> b (view mm): the line, two filled arrowheads whose tips touch a and b (outside, pointing in,
    on a span shorter than two arrowheads and TEXT_CLEAR), and the text along it on the *out* side, reading from the
    bottom or the right: centred while its width and TEXT_CLEAR fit the span, else just past the far end (b). *feet*: the two points it
    measures, when the dimension line stands off them. All its parts carry the same DimInfo. *look*: what was chosen of
    its style (dimension_style.py): other ends, the size and the place of the text."""
    d = Drawing()
    a, b = _v2(a), _v2(b)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return d
    u = _unit(b - a)
    if u is None:
        return d
    span = float(np.linalg.norm(b - a))
    o = np.asarray(out, float).reshape(2)
    o = _unit(o - u * float(o @ u)) if np.isfinite(o).all() else None
    o = np.array([-u[1], u[0]]) if o is None else o
    look = look or {}
    grow = float(look.get("size", 13)) / 13.0
    height = DIM_TEXT * grow
    line, tris = _arrow_pieces(a, b)
    text = str(text or "")
    if look.get("ends", "arrow") != "arrow" or grow != 1.0:
        line, tris = _other_ends(d, a, b, look.get("ends", "arrow"), grow, rgb)
    gap = _text_w(text, height) / 2 + 1.0
    if look.get("place") == "centre" and text and span > 2 * gap + 1.0:  # the text stands in a gap of the line
        m = (a + b) / 2
        d.line("dim", np.array([line[0], m - u * gap]), rgb=rgb)
        d.line("dim", np.array([m + u * gap, line[1]]), rgb=rgb)
    else:
        d.line("dim", line, rgb=rgb)
    for t in tris:
        d.fill("dim", [t], rgb=rgb)
    if not text:
        return d
    ang, along, up = _text_frame(u)
    side = 1.0 if float(o @ up) >= 0 else -1.0
    valign = "bottom" if side > 0 else "top"
    if look.get("place") == "centre" and span > 2 * gap + 1.0:
        pos, align, valign = (a + b) / 2, "center", "middle"
    elif span >= _text_w(text, height) + TEXT_CLEAR:
        pos, align = (a + b) / 2 + up * side * TEXT_OFF, "center"
    else:
        pos = b + u * PAST_END + up * side * TEXT_OFF
        align = "left" if float(along @ u) > 0 else "right"
    t = d.text("dim", pos, text, height, ang, align, valign, rgb)
    p, q = (a, b) if feet is None else (_v2(feet[0]), _v2(feet[1]))
    info = DimInfo(a, b, p, q, text, t.corners().mean(0), ang, settings.current().k, own_text, rgb,
                   dict(look) or None)
    for prim in d.prims:
        prim.dim = info
    return d


# ---- what a plan's chains go round ------------------------------------------------------------------------------------

def _linear(g):
    """Every ring and line of a geometry."""
    for p in shapely.get_parts(g):
        t = p.geom_type
        if t == "Polygon":
            yield p.exterior
            yield from p.interiors
        elif t in ("LineString", "LinearRing"):
            yield p
        elif t.startswith("Multi") or t == "GeometryCollection":
            yield from _linear(p)


def dominant_angle(geom) -> float:
    """Degrees in (-45, 45]: the edges' length-weighted direction modulo 90°, 0 within ANGLE_SNAP of it."""
    sx = sy = 0.0
    if geom is None:
        return 0.0
    for ring in _linear(geom):
        c = np.asarray(ring.coords, float)[:, :2]
        if len(c) < 2:
            continue
        dv = np.diff(c, axis=0)
        length = np.hypot(dv[:, 0], dv[:, 1])
        th = 4.0 * np.arctan2(dv[:, 1], dv[:, 0])
        sx += float((length * np.cos(th)).sum())
        sy += float((length * np.sin(th)).sum())
    if math.hypot(sx, sy) < 1e-12:
        return 0.0
    a = math.degrees(math.atan2(sy, sx)) / 4.0
    return 0.0 if abs(a) < ANGLE_SNAP else a


def _drawn_segments(drawing, classes=("cut", "outline")) -> np.ndarray:
    """(M, 2, 2) every straight piece of the drawing's lines of those classes."""
    out = []
    for p in drawing.prims:
        if isinstance(p, Line) and p.cls in classes and len(p.pts) >= 2:
            q = np.vstack([p.pts, p.pts[:1]]) if p.closed else p.pts
            out.append(np.stack([q[:-1], q[1:]], axis=1))
    if not out:
        return np.zeros((0, 2, 2))
    s = np.concatenate(out)
    return s[np.isfinite(s).all(axis=(1, 2)) & (np.linalg.norm(s[:, 1] - s[:, 0], axis=1) > 0)]


def _prim_points(drawing) -> np.ndarray:
    """(N, 2) every point of every primitive (texts by their estimated box)."""
    out = []
    for p in drawing.prims:
        if isinstance(p, Line):
            out.append(p.pts)
        elif hasattr(p, "rings"):
            out.extend(p.rings)
        elif isinstance(p, Text):
            out.append(p.corners())
    out = [np.asarray(q, float).reshape(-1, 2) for q in out if len(q)]
    if not out:
        return np.zeros((0, 2))
    allp = np.concatenate(out)
    return allp[np.isfinite(allp).all(1)]


def _fixture_design(key: str) -> bool:
    """True for a library design that sits in or against a wall without being one (FIXTURES, any door or window)."""
    if key.startswith(("door_", "window_")):
        return True
    try:
        from .. import designs
        return designs.design(key).category in FIXTURES
    except Exception:
        return False


def _fixture_keys(ctx) -> set:
    """Keys of the items a plan's chains never measure: doors, and models of the library's doors, windows,
    balconies, planters and the like (their frames, sills, leaves and pots stick out of the walls)."""
    out = {it.key for it in ctx.scene.items if it.door}
    try:
        source = {m.id: str(getattr(m, "source", "") or "") for m in getattr(ctx.project, "models", None) or ()}
    except Exception:
        source = {}
    for it in ctx.scene.items:
        key = it.key
        if isinstance(key, tuple) and len(key) == 2 and key[0] == "m":
            src = source.get(key[1], "")
            if src.startswith("design:") and _fixture_design(src[7:]):
                out.add(key)
    return out


def _shadow(ctx, it) -> list:
    """What an item covers below the plan's cut (view mm, valid polygons); a very big mesh by its convex hull."""
    T = np.asarray(it.tris, float).reshape(-1, 3, 3)
    if ctx.clip is not None and len(T):
        T = linework.clip_triangles(T, ctx.clip[0], ctx.clip[1])
    if not len(T):
        return []
    V = ctx.to_view(T.reshape(-1, 3)).reshape(-1, 3, 2)
    V = V[np.isfinite(V).all(axis=(1, 2))]
    if not len(V):
        return []
    k = _k(ctx)
    if len(V) > MAX_SHADOW_TRIS:
        return _polys(shapely.multipoints(V.reshape(-1, 2)).convex_hull)
    tris = shapely.polygons(V)
    tris = tris[shapely.area(tris) > 1e-9]
    if not len(tris):
        return []
    return _polys(shapely.union_all(tris, grid_size=GRID * k).simplify(SIMPLIFY * k))


def _views_regions(ctx) -> dict | None:
    """{item key: [its regions]} of the cut the view already made (kinds.run_view cuts every item but the doors), or
    None when there is none to take them from. Keys that are not unique are left out (they are cut again)."""
    cut = ctx.cut
    if cut is None or ctx.clip is None:
        return None
    count = Counter(it.key for it in ctx.scene.items if not it.door)
    out = {k: [] for k, n in count.items() if n == 1}
    for r in cut.regions:
        if r.key in out:
            out[r.key].append(r)
    return out


def _item_lines(it, clip, proj) -> list:
    """An item's cut lines (view mm), as section.cut draws them: every loop closed, every open chain."""
    n = np.asarray(clip[1], float).reshape(3)
    n = n / np.linalg.norm(n)
    at = np.asarray(clip[0], float).reshape(3) - n * float(getattr(section, "NUDGE", 0.0))
    segs = section.plane_segments(it.tris, at, n)
    if len(segs) == 0:
        return []
    loops, opens = section.chain_loops(segs)
    out = []
    for lp in loops:
        l2 = np.asarray(proj.to_view(lp), float)
        out.append(np.vstack([l2, l2[:1]]))
    return out + [np.asarray(proj.to_view(o), float) for o in opens]


def _structure(ctx) -> tuple:
    """What a plan's chains measure, view mm: (cut, lines, footprints, low). cut: the cut regions of every item but
    the fixtures (_fixture_keys) and the trees, unioned; lines: those items' cut lines (loops and open chains);
    footprints: the typed buildings standing at or below the cut, each its own; low: per other item the cut misses,
    what it covers below the cut (its footprint, else its triangles' outline). A design of fixtures alone is measured
    by them. Each item's regions come from the view's own cut where it has one (_views_regions)."""
    items = [it for it in ctx.scene.items if not it.door and not _scene.is_tree(it)]
    fixed = _fixture_keys(ctx)
    items = [it for it in items if it.key not in fixed] or items
    clip = ctx.clip
    try:
        cut_z = float(np.asarray(clip[0], float).reshape(3)[2]) if clip is not None else math.inf
    except (TypeError, ValueError):
        cut_z = math.inf
    made = _views_regions(ctx)
    regions, lines, feet, low = [], [], [], []
    for it in items:
        got_lines, got_regions = [], []
        if clip is not None:
            try:
                if made is not None and it.key in made:
                    got_lines, got_regions = _item_lines(it, clip, ctx.proj), made[it.key]
                else:
                    got = section.cut([it], clip[0], clip[1], ctx.proj)
                    got_lines, got_regions = got.lines, got.regions
            except Exception:
                got_lines, got_regions = [], []
        its = [np.asarray(ln, float).reshape(-1, 2) for ln in got_lines]
        its = [ln for ln in its if len(ln) >= 2 and np.isfinite(ln).all()]
        lines += its
        regions += [p for r in got_regions for p in _polys(r.polygon)]
        fp = getattr(it, "footprint", None)
        stands = not float(getattr(it, "base_z", 0.0)) > cut_z + 1e-9
        if isinstance(it.key, tuple) and it.key[:1] == ("b",):
            feet += _view_poly(ctx, fp) if fp is not None and stands else []
        elif not its:
            low += _view_poly(ctx, fp) if fp is not None and stands else _shadow(ctx, it)
    cut = []
    if regions:
        k = _k(ctx)
        try:
            cut = _polys(shapely.union_all(regions, grid_size=GRID * k).simplify(SIMPLIFY * k))
        except Exception:
            cut = _polys(unary_union(regions))
    return cut, lines, feet, low


def _turning(c, closed: bool) -> np.ndarray:
    """Which points of a polyline (closed: a ring, not repeating its first point) turn by CORNER_TURN or more; an
    open line's two ends never do."""
    out = np.zeros(len(c), bool)
    if closed:
        d1, d2, at = c - np.roll(c, 1, axis=0), np.roll(c, -1, axis=0) - c, slice(None)
    elif len(c) >= 3:
        d1, d2, at = c[1:-1] - c[:-2], c[2:] - c[1:-1], slice(1, -1)
    else:
        return out
    n = np.linalg.norm(d1, axis=1) * np.linalg.norm(d2, axis=1)
    out[at] = np.where(n > 0, (d1 * d2).sum(1) / np.where(n > 0, n, 1.0), 1.0) < _COS_CORNER
    return out


def _line_corners(c, closed: bool, k: float) -> np.ndarray:
    """(N, 2) the corners of a polyline (closed: a ring): where it turns by CORNER_TURN or more, points within
    SIMPLIFY of the line through their neighbours dropped first, never a loose end. A ring adds its extreme points
    along the frame's axes where no corner is there, so a round shape has stops too."""
    try:
        c = shapely.get_coordinates(shapely.simplify(LineString(np.asarray(c, float)), SIMPLIFY * k))
    except Exception:
        return np.zeros((0, 2))
    if len(c) >= 2:
        c = c[np.r_[True, np.linalg.norm(np.diff(c, axis=0), axis=1) > GRID * k]]
    if closed:
        if len(c) >= 2 and np.linalg.norm(c[0] - c[-1]) <= GRID * k:
            c = c[:-1]
        if len(c) < 3:
            return np.zeros((0, 2))
    corner = _turning(c, closed)
    out = [c[corner]]
    if closed:
        for axis in (0, 1):
            for sign in (1.0, -1.0):
                v = c[:, axis] * sign
                at = v >= v.max() - SIMPLIFY * k
                if not corner[at].any():
                    out.append(c[np.flatnonzero(at)[:1]])
    return np.concatenate(out)


def _poly_corners(polys, k: float) -> np.ndarray:
    """(N, 2) the corners of the polygons' outer rings (holes lie inside what the plan covers: never seen)."""
    out = [_line_corners(np.asarray(p.exterior.coords, float), True, k) for p in polys]
    return np.concatenate(out) if out else np.zeros((0, 2))


def _rings(polys) -> list:
    return [LineString(r.coords) for p in polys for r in [p.exterior, *p.interiors] if len(r.coords) >= 2]


def _closed(faces, k: float):
    """What the plan covers: the faces unioned, openings narrower than twice CLOSE_M closed, holes filled (or None)."""
    faces = [f for f in faces if f is not None and not f.is_empty]
    if not faces:
        return None
    r = CLOSE_M * k
    try:
        closed = shapely.union_all(faces).buffer(r).buffer(-r)
    except Exception:
        return None
    filled = [Polygon(p.exterior) for p in _polys(closed)]
    return shapely.union_all(filled) if filled else None


def _shrunk(sil, k: float):
    if sil is None:
        return None
    s = sil.buffer(-SIL_SHRINK * k)
    if s.is_empty:
        return None
    shapely.prepare(s)
    return s


@dataclass
class _Frame:
    """A plan's structure in its own frame (turned by -alpha; view = local @ R.T). Rank 0 is what the plan cuts (and
    the typed buildings' footprints), rank 1 what lies below the cut; a ray from a corner of rank r is stopped by the
    structure of rank r and lower (a plinth never hides the walls above it)."""
    R: np.ndarray
    parts: np.ndarray  # every drawn cut and outline line, merged (chain texts keep clear of them)
    trees: tuple  # per rank: an STRtree of the structure's lines (rays stop at them), or None
    sils: tuple  # per rank: the structure's silhouette shrunk by SIL_SHRINK (prepared), or None
    sil_full: object  # the whole structure's silhouette
    corners: np.ndarray  # (N, 2)
    rank: np.ndarray  # (N,)
    pts: np.ndarray  # (M, 2) every point of the structure
    ext: np.ndarray  # (K, 2) every point of everything drawn so far
    k: float = 10.0  # view mm per metre


def _plan_frame(ctx) -> _Frame | None:
    k = _k(ctx)
    cut, lines, feet, low = _structure(ctx)
    opens = [ln for ln in lines if np.linalg.norm(ln[0] - ln[-1]) > GRID * k]
    shape = cut + feet + low + [LineString(ln) for ln in opens]
    if not shape:
        return None
    alpha = dominant_angle(shapely.GeometryCollection(shape))
    R = _rot(alpha)

    def turn(g):
        return shapely.transform(g, lambda c: c @ R) if alpha else g

    cut, feet, low = [turn(p) for p in cut], [turn(p) for p in feet], [turn(p) for p in low]
    lines = [ln @ R for ln in lines]
    opens = [ln @ R for ln in opens]
    hi = [LineString(ln) for ln in lines] + _rings(feet) + _rings(cut)
    every = hi + _rings(low)
    if not every:
        return None
    try:
        noded = shapely.union_all([LineString(ln) for ln in lines], grid_size=GRID * k) if lines else None
        faces = list(shapely.get_parts(shapely.polygonize(shapely.get_parts(noded)))) if noded is not None else []
    except Exception:
        faces = []
    sil_hi = _closed(faces + cut + feet, k)
    sil_all = _closed(faces + cut + feet + low, k)
    rank0 = [_poly_corners(cut + feet, k)] + [_line_corners(ln, False, k) for ln in opens]
    C0 = np.concatenate(rank0) if rank0 else np.zeros((0, 2))
    C1 = _poly_corners(low, k)
    corners = np.concatenate([C0, C1])
    rank = np.r_[np.zeros(len(C0), np.int64), np.ones(len(C1), np.int64)]
    if len(corners):  # one corner per point, the lower rank kept
        _, first = np.unique(np.round(corners / (GRID * k)).astype(np.int64), axis=0, return_index=True)
        first = np.sort(first)
        corners, rank = corners[first], rank[first]
    pts = shapely.get_coordinates(every)
    segs = _drawn_segments(ctx.drawing)
    drawn = shapely.linestrings(segs @ R) if len(segs) else np.array(every, dtype=object)
    try:
        parts = shapely.get_parts(shapely.line_merge(shapely.union_all(drawn, grid_size=GRID * k)))
    except Exception:
        parts = np.array(every, dtype=object)
    ext = _prim_points(ctx.drawing)
    return _Frame(R, parts, (shapely.STRtree(hi) if hi else None, shapely.STRtree(every)),
                  (_shrunk(sil_hi, k), _shrunk(sil_all, k)), sil_all, corners, rank, pts,
                  ext @ R if len(ext) else ext, k)


def _seen(fr: _Frame, P, O, w_to: float, rank: int = 1) -> np.ndarray:
    """Which points see out of the plan along O: a ray from each, out to w_to, meets no line of the structure of
    *rank* and lower and does not enter its silhouette."""
    if not len(P):
        return np.zeros(0, bool)
    eps = RAY_EPS * fr.k
    start = P + O * eps
    end = P + O[None, :] * np.maximum(w_to - P @ O, 2 * eps)[:, None]
    rays = shapely.linestrings(np.stack([start, end], axis=1))
    hit = np.zeros(len(P), bool)
    tree, sil = fr.trees[rank], fr.sils[rank]
    if tree is not None:
        hit[np.unique(tree.query(rays, predicate="intersects")[0])] = True
    if sil is not None:
        hit |= shapely.intersects(rays, sil)
    return ~hit


def _foot(fr: _Frame, s: float, A, O, lo: float, hi: float) -> float:
    """How far out (along O) the structure reaches at s along A; hi when the line misses it."""
    try:
        line = LineString([A * s + O * (lo - 1.0), A * s + O * (hi + 1.0)])
        tree = fr.trees[-1]
        geoms = list(tree.geometries.take(tree.query(line, predicate="intersects")))
        geoms += [fr.sil_full] if fr.sil_full is not None else []
        c = np.concatenate([np.zeros((0, 2))] + [shapely.get_coordinates(line.intersection(g)) for g in geoms])
    except Exception:
        return hi
    return float((c @ O).max()) if len(c) else hi


def merge_stops(vals, feet, gap: float, rank=None) -> tuple[list, list]:
    """Stops along a side, sorted, none closer than *gap* but the side's two ends: the stops of the lowest rank (what
    the plan cuts, chain points) are taken first, a higher rank's (what lies below the cut) only where they keep the
    gap; within a rank its two extremes first, then the rest from the low end. feet: how far out the plan reaches at
    each stop (the largest of those it stands for)."""
    v = np.asarray(vals, float).reshape(-1)
    f = np.asarray(feet, float).reshape(-1)
    r = np.zeros(len(v), np.int64) if rank is None else np.asarray(rank, np.int64).reshape(-1)
    if not len(v):
        return [], []
    order = []
    for rk in np.unique(r):
        idx = np.flatnonzero(r == rk)
        idx = idx[np.argsort(v[idx], kind="stable")]
        order += [int(idx[0]), int(idx[-1])] + [int(i) for i in idx[1:-1]]
    lo, hi = order[0], order[1]
    kept = [lo] + ([hi] if v[hi] - v[lo] > 1e-9 else [])
    for i in order[2:] if len(order) > 2 else []:
        if np.abs(v[kept] - v[i]).min() >= gap:
            kept.append(i)
    ks = np.sort(v[kept])
    near = np.abs(v[:, None] - ks[None, :]).argmin(axis=1)
    kf = [float(f[near == j].max()) for j in range(len(ks))]
    return [float(s) for s in ks], kf


# ---- chains -----------------------------------------------------------------------------------------------------------

@dataclass
class _Chain:
    A: np.ndarray  # along, in the plan's frame
    O: np.ndarray  # out
    ks: list  # stops along A
    kf: list  # how far out the plan reaches at each
    W: float  # the outer edge of everything drawn on this side
    full: bool = True  # the chain reaches both of the side's extremes
    total_off: float = TOTAL_GAP

    @property
    def has_total(self) -> bool:
        return self.full and len(self.ks) > 2

    @property
    def wc(self) -> float:
        return self.W + CHAIN_GAP

    @property
    def wt(self) -> float:
        return self.wc + self.total_off

    def at(self, s, w) -> np.ndarray:
        return self.A * s + self.O * w

    def box(self, s0, s1, w0, w1) -> tuple:
        """The local axis-aligned box of an along/out range."""
        p, q = self.at(s0, w0), self.at(s1, w1)
        return min(p[0], q[0]), min(p[1], q[1]), max(p[0], q[0]), max(p[1], q[1])


@dataclass
class _Side:
    A: np.ndarray
    O: np.ndarray
    W: float
    cv: np.ndarray  # seen corners: along, out, rank
    cf: np.ndarray
    cr: np.ndarray
    cp: np.ndarray  # registered chain points: along, how far out the plan reaches there
    pf: np.ndarray
    wins: np.ndarray  # along: the chain points on this side (a corner next to one gives way to it)

    def end_depth(self) -> float:
        """How far behind the outer edge the deeper of the side's two extremes lies (inf when it has none)."""
        vals, feet = np.concatenate([self.cv, self.cp]), np.concatenate([self.cf, self.pf])
        if len(vals) < 2:
            return math.inf
        lo, hi = vals.min(), vals.max()
        return self.W - min(feet[vals <= lo + MIN_STOP_GAP].max(), feet[vals >= hi - MIN_STOP_GAP].max())

    def stops(self, k: float, overall: bool) -> _Chain | None:
        """The side's chain: its stops merged (the gap growing until at most MAX_STOPS), none deeper than MAX_DEPTH
        but its extremes (END_DEPTH, any depth when it carries the overall size)."""
        gap = MIN_STOP_GAP
        for _ in range(200):
            keep = np.ones(len(self.cv), bool)
            if len(self.wins) and len(self.cv):
                keep = np.abs(self.cv[:, None] - self.wins[None, :]).min(axis=1) >= max(CHAIN_POINT_WINS * k, gap)
            vals = np.concatenate([self.cv[keep], self.cp])
            feet = np.concatenate([self.cf[keep], self.pf])
            rank = np.concatenate([self.cr[keep], np.zeros(len(self.cp), np.int64)])
            if len(vals) < 2:
                return None
            lo, hi = vals.min(), vals.max()
            at_lo, at_hi = vals <= lo + gap, vals >= hi - gap
            lo_ok = overall or self.W - feet[at_lo].max() <= END_DEPTH * k + 1e-6
            hi_ok = overall or self.W - feet[at_hi].max() <= END_DEPTH * k + 1e-6
            sel = self.W - feet <= MAX_DEPTH * k + 1e-6
            if lo_ok:
                sel |= at_lo
            if hi_ok:
                sel |= at_hi
            if sel.sum() < 2:
                return None
            ks, kf = merge_stops(vals[sel], feet[sel], gap, rank[sel])
            if len(ks) <= MAX_STOPS:
                return _Chain(self.A, self.O, ks, kf, self.W, full=bool(lo_ok and hi_ok)) if len(ks) >= 2 else None
            gap *= 1.25
        return None


def plan_chains(ctx) -> None:
    """Arrowed chains along every side of a plan, CHAIN_GAP beyond everything drawn, and a total chain TOTAL_GAP
    beyond that when a side has more than one span and reaches both its extremes; extension lines from EXT_GAP off
    each stop's corner to EXT_OVER past their chain. Stops: the corners of the structure (_structure: footprints,
    the jambs and corners of what the plan cuts, an uncut item's outline; never doors, window frames, sills or
    planters) where its outline turns by CORNER_TURN or more, truly seen from that side, and every registered chain
    point, where a chain point on the side wins over a corner within CHAIN_POINT_WINS of it; none deeper than
    MAX_DEPTH behind the side's outer edge but its extremes (END_DEPTH; any depth on the side of each opposite pair
    whose extremes lie shallower, so the overall length and width show). Stops are rounded to the centimetre before
    the spans are taken, so they add up to the total. All on "dim"."""
    if not _looks_down(ctx):
        return
    fr = _plan_frame(ctx)
    if fr is None:
        return
    k = _k(ctx)
    P = kinds.chain_points(ctx)
    P = ctx.to_view(P) @ fr.R if len(P) else np.zeros((0, 2))
    P = P[np.isfinite(P).all(1)]
    sides: list = []
    for along, out in _SIDES:
        A, O = np.array(along), np.array(out)
        s_geo, w_geo = fr.pts @ A, fr.pts @ O
        s0, s1, Wg = float(s_geo.min()), float(s_geo.max()), float(w_geo.max())
        if s1 - s0 < 1e-6:
            sides.append(None)
            continue
        W = max(Wg, float((fr.ext @ O).max())) if len(fr.ext) else Wg
        seen = np.zeros(len(fr.corners), bool)
        for r in (0, 1):
            at = fr.rank == r
            if at.any():
                seen[at] = _seen(fr, fr.corners[at], O, Wg + 1.0, r)
        C, Cr = fr.corners[seen], fr.rank[seen]
        Ps = P[((P @ A) >= s0 - 1e-6) & ((P @ A) <= s1 + 1e-6)] if len(P) else np.zeros((0, 2))
        cp = Ps @ A
        pf = np.array([_foot(fr, float(s), A, O, float(w_geo.min()), Wg) for s in cp]).reshape(-1)
        wins = cp[(pf - Ps @ O) <= CHAIN_POINT_WINS * k + 1e-6] if len(cp) else cp
        sides.append(_Side(A, O, W, C @ A, C @ O, Cr, cp, pf, wins))
    depth = [math.inf if s is None else s.end_depth() for s in sides]
    chains = []
    for i, side in enumerate(sides):
        if side is None:
            continue
        j = i ^ 1  # top <-> bottom, right <-> left
        overall = depth[i] < depth[j] or (depth[i] == depth[j] and i < j)
        c = side.stops(k, overall)
        if c is not None:
            chains.append(c)
    if chains:
        _draw_chains(ctx.drawing, chains, fr, k)


def _chain_geometry(c: _Chain) -> tuple:
    """(lines, triangles, whose lines, whose triangles) of a chain in the plan's frame: its spans, its total, its
    extension lines; whose: the number of the span each is a part of, TOTAL for the total."""
    lines, tris, of_line, of_tri = [], [], [], []
    for i, (sa, sb) in enumerate(zip(c.ks[:-1], c.ks[1:])):
        line, tr = _arrow_pieces(c.at(sa, c.wc), c.at(sb, c.wc))
        lines.append(line)
        tris += tr
        of_line.append(i)
        of_tri += [i] * len(tr)
    if c.has_total:
        line, tr = _arrow_pieces(c.at(c.ks[0], c.wt), c.at(c.ks[-1], c.wt))
        lines.append(line)
        tris += tr
        of_line.append(TOTAL)
        of_tri += [TOTAL] * len(tr)
    last = len(c.ks) - 1
    for i, (s, f) in enumerate(zip(c.ks, c.kf)):
        top = (c.wt if c.has_total and i in (0, last) else c.wc) + EXT_OVER
        start = min(f, c.W) + EXT_GAP
        if top > start:
            lines.append(np.array([c.at(s, start), c.at(s, top)]))
            of_line.append(min(i, last - 1))
    return lines, tris, of_line, of_tri


class _Placer:
    """Finds room for texts (local axis-aligned boxes): clear of placed texts, of the static lines and of leaders."""

    def __init__(self, static: list):
        self.tree = shapely.STRtree(static)
        self.boxes: list = []
        self.leaders: list = []

    def clear(self, box, leader=None) -> bool:
        b = (box[0] - TEXT_PAD, box[1] - TEXT_PAD, box[2] + TEXT_PAD, box[3] + TEXT_PAD)
        if self.boxes:
            B = np.array(self.boxes)
            if ((B[:, 0] < b[2]) & (B[:, 2] > b[0]) & (B[:, 1] < b[3]) & (B[:, 3] > b[1])).any():
                return False
        g = shapely.box(*b)
        if len(self.tree.query(g, predicate="intersects")):
            return False
        if self.leaders and shapely.intersects(np.array(self.leaders, dtype=object), g).any():
            return False
        if leader is not None and self.boxes:
            B = np.array(self.boxes)
            if shapely.intersects(shapely.box(B[:, 0], B[:, 1], B[:, 2], B[:, 3]), LineString(leader)).any():
                return False
        return True

    def take(self, box, leader=None) -> None:
        self.boxes.append(tuple(float(v) for v in box))
        if leader is not None:
            self.leaders.append(LineString(leader))


def _candidates(c: _Chain, sa: float, sb: float, w: float, tw: float, first: bool, last: bool):
    """(s0, s1, w0, w1, leader or None) places for the text of the span sa..sb on the chain at w, best first: its usual
    place, then the other side of the chain, then a second row further out (sliding along) with a leader from the
    span's middle. The usual place is centred on the span while the text fits it; a text that doesn't goes just past
    the chain's end when its span is the chain's first or last, and never alongside another span of the chain."""
    h, m = DIM_TEXT, (sa + sb) / 2
    if tw + TEXT_CLEAR <= sb - sa:
        starts = [m - tw / 2]
    else:
        starts = ([sb + PAST_END] if last else []) + ([sa - PAST_END - tw] if first else [])
    for w0 in (w + TEXT_OFF, w - TEXT_OFF - h):
        for lo in starts:
            yield lo, lo + tw, w0, w0 + h, None
    r0 = w + TEXT_OFF + h + ROW_GAP
    steps = int((2 * tw + (sb - sa)) / ROW_SHIFT)
    for i in range(2 * steps + 1):
        cen = m + ((i + 1) // 2) * ROW_SHIFT * (1 if i % 2 else -1)
        lo, hi = cen - tw / 2, cen + tw / 2
        tip = min(max(m, lo + 0.3), hi - 0.3)
        yield lo, hi, r0, r0 + h, [c.at(m, w), c.at(tip, r0 - 0.2)]


def _draw_chains(drawing, chains: list, fr: _Frame, k: float) -> None:
    static_geo = list(fr.parts)
    style = settings.dims()
    for attempt in range(2):
        geo = [_chain_geometry(c) for c in chains]
        static = static_geo + [LineString(l) for g in geo for l in g[0]] + [Polygon(t) for g in geo for t in g[1]]
        placer = _Placer(static)
        jobs = []
        for ci, c in enumerate(chains):
            n = len(c.ks) - 1
            at = [style.steps((s - c.ks[0]) / k) for s in c.ks]  # stops to the last decimal shown: the spans add up
            spans = [(c.ks[0], c.ks[-1], c.wt, True, True, at[-1], TOTAL)] if c.has_total else []
            spans += [(sa, sb, c.wc, i == 0, i == n - 1, at[i + 1] - at[i], i)
                      for i, (sa, sb) in enumerate(zip(c.ks[:-1], c.ks[1:]))]
            for sa, sb, w, is_first, is_last, steps, which in spans:
                text = style.of_steps(steps)
                tw = _text_w(text, DIM_TEXT)
                jobs.append((tw + TEXT_CLEAR > sb - sa, ci, sa, sb, w, is_first, is_last, text, tw, which))
        jobs.sort(key=lambda j: j[0])  # texts centred on their spans first; those that don't fit find room round them
        texts, need = [], set()
        for _short, ci, sa, sb, w, is_first, is_last, text, tw, which in jobs:
            c = chains[ci]
            first = got = None
            for s0, s1, w0, w1, leader in _candidates(c, sa, sb, w, tw, is_first, is_last):
                lb = None if leader is None else [np.asarray(p) for p in leader]
                first = first or (s0, s1, w0, w1, lb)
                if placer.clear(c.box(s0, s1, w0, w1), lb):
                    got = (s0, s1, w0, w1, lb)
                    break
            if got is None:
                need.add(ci)
                got = first
            placer.take(c.box(*got[:4]), got[4])
            texts.append((ci, got, text, which))
        grow = [ci for ci in need if chains[ci].has_total and chains[ci].total_off == TOTAL_GAP]
        if attempt or not grow:
            break
        for ci in grow:  # room for a second row of texts between the chain and its total
            chains[ci].total_off = TOTAL_GAP + DIM_TEXT + ROW_GAP
    RT = fr.R.T
    info = {}
    for ci, (s0, s1, w0, w1, _leader), text, which in texts:
        c = chains[ci]
        i, j, w = (0, len(c.ks) - 1, c.wt) if which == TOTAL else (which, which + 1, c.wc)
        p, q = (c.at(c.ks[n], min(c.kf[n], c.W)) @ RT for n in (i, j))
        info[ci, which] = DimInfo(c.at(c.ks[i], w) @ RT, c.at(c.ks[j], w) @ RT, p, q, text,
                                  c.at((s0 + s1) / 2, (w0 + w1) / 2) @ RT, _text_frame(fr.R @ c.A)[0], k)
    for ci, (lines, tris, of_line, of_tri) in enumerate(geo):
        for line, n in zip(lines, of_line):
            drawing.line("dim", line @ RT).dim = info[ci, n]
        for t, n in zip(tris, of_tri):
            drawing.fill("dim", [t @ RT]).dim = info[ci, n]
    for ci, (s0, s1, w0, w1, leader), text, which in texts:
        c = chains[ci]
        if leader is not None:
            drawing.line("dim", np.array(leader) @ RT)
        ang = _text_frame(fr.R @ c.A)[0]
        drawing.text("dim", c.at((s0 + s1) / 2, (w0 + w1) / 2) @ RT, text, DIM_TEXT, ang).dim = info[ci, which]


# ---- labels -----------------------------------------------------------------------------------------------------------

def room_label(drawing, centre_mm, name, area_m2, size: tuple | None) -> None:
    """A red block centred on *centre_mm*: the name, "12.50 m²" and, with a size (L, W) in metres, "5.00 × 2.50"."""
    c = np.asarray(centre_mm, float).reshape(-1)
    if len(c) != 2 or not np.isfinite(c).all():
        return
    rows = []
    if name:
        rows.append((str(name), True))
    try:
        area = float(area_m2)
        if math.isfinite(area):
            rows.append((settings.dims().area(area), False))
    except (TypeError, ValueError):
        pass
    try:
        if size is not None:
            L, W = float(size[0]), float(size[1])
            if math.isfinite(L) and math.isfinite(W):
                rows.append((f"{fmt_m(L)} × {fmt_m(W)}", False))
    except (TypeError, ValueError, IndexError):
        pass
    pitch = DIM_TEXT * LINE_PITCH
    top = c[1] + (len(rows) - 1) * pitch / 2
    for i, (text, bold) in enumerate(rows):
        drawing.text("text", (c[0], top - i * pitch), text, DIM_TEXT, rgb=RED, bold=bold)


def rect_size(poly) -> tuple | None:
    """(L, W), longer side first, when *poly* is a rectangle (its minimum rotated rectangle within 1 % of its area)."""
    try:
        r = poly.minimum_rotated_rectangle
        if r.geom_type != "Polygon" or abs(r.area - poly.area) > 0.01 * poly.area:
            return None
        c = np.asarray(r.exterior.coords, float)
        e1, e2 = float(np.linalg.norm(c[1] - c[0])), float(np.linalg.norm(c[2] - c[1]))
    except Exception:
        return None
    return max(e1, e2), min(e1, e2)


def building_labels(ctx, sizes: bool = True) -> None:
    """Each building's label at its footprint's representative point (plans and site plans)."""
    if not _looks_down(ctx):
        return
    for it in ctx.scene.items:
        if it.key[0] != "b" or it.door:
            continue
        ps = _polys(getattr(it, "footprint", None))
        if not ps:
            continue
        fp = unary_union(ps)
        try:
            c = fp.representative_point()
        except Exception:
            continue
        name = it.name or f"Building {it.key[1]}"
        room_label(ctx.drawing, ctx.to_view(np.array([[c.x, c.y]]))[0], name, fp.area,
                   rect_size(fp) if sizes else None)


# ---- levels -----------------------------------------------------------------------------------------------------------

def _ridge(b):
    """(z, name) of the top of a building's drawn roof: top_z, else its roof piece's top; "Top" for a flat roof."""
    piece = getattr(b, "roof", None)
    kind = str(getattr(getattr(piece, "spec", None), "kind", "") or "")
    name = "Top" if kind == "flat" else "Ridge"
    if getattr(b, "top_z", None) is not None:
        try:
            return float(b.top_z), name
        except (TypeError, ValueError):
            return None
    if piece is not None:
        try:
            return float(piece.top()), name
        except Exception:
            return None
    return None


KEPT_EPS = 1e-6  # m: an item reaching less than this past a section's plane lies on its removed side


def _kept(ctx, it) -> bool:
    """A section (a level view with a clip plane) keeps what lies on its normal's side: an item wholly on the removed
    side (or only touching the plane) has no levels there. Elevations and plans keep every item."""
    if ctx.clip is None or not _looks_level(ctx):
        return True
    try:
        o = np.asarray(ctx.clip[0], float).reshape(3)
        n = np.asarray(ctx.clip[1], float).reshape(3)
        d = (np.asarray(it.tris, float).reshape(-1, 3) - o) @ n
    except (TypeError, ValueError):
        return True
    d = d[np.isfinite(d)]
    return bool(len(d)) and float(d.max()) > KEPT_EPS


def levels(ctx) -> list:
    """[(z, name)] low to high: each building's base "Ground", eaves "Eaves" and roof top "Ridge" ("Top" when flat);
    the other items' lowest base (a model's lowest point, a room level's floor) "Ground" and highest point "Top";
    never the trees (scene.is_tree), and on a section only what it keeps (_kept); merged within LEVEL_MERGE (the
    building's name wins), at most MAX_LEVELS."""
    bmap = {b.id: b for b in getattr(ctx.project, "buildings", None) or []}
    cand = []  # (z, priority, name)
    lows, highs = [], []
    for it in ctx.scene.items:
        if it.door or _scene.is_tree(it) or not _kept(ctx, it):
            continue
        b = bmap.get(it.key[1]) if it.key[0] == "b" else None
        if b is not None:
            cand += [(float(b.base_z), 0, "Ground"), (float(b.roof_z), 1, "Eaves")]
            r = _ridge(b)
            if r is not None:
                cand.append((r[0], 2, r[1]))
        elif it.key[0] == "b":
            cand.append((float(it.base_z), 0, "Ground"))
        else:
            z = np.asarray(it.tris, float).reshape(-1, 3)[:, 2]
            z = z[np.isfinite(z)]
            if len(z):
                base = float(it.base_z)
                lows.append(base if math.isfinite(base) else float(z.min()))
                highs.append(float(z.max()))
    if lows:
        cand += [(min(lows), 0, "Ground"), (max(highs), 3, "Top")]
    cand = sorted((c for c in cand if math.isfinite(c[0])), key=lambda c: c[0])
    out = []
    for z, pri, name in cand:
        if out and z - out[-1][3] <= LEVEL_MERGE:
            if pri < out[-1][1]:
                out[-1] = (z, pri, name, out[-1][3])
            continue
        out.append((z, pri, name, z))
    if len(out) > MAX_LEVELS:
        out = [out[i] for i in np.unique(np.round(np.linspace(0, len(out) - 1, MAX_LEVELS)).astype(int))]
    return [(z, name) for z, _p, name, _first in out]


def _right_edge(ctx) -> float:
    xs = []
    bb = ctx.drawing.bbox()
    if bb is not None:
        xs.append(bb[2])
    t = ctx.scene.tris(exclude_doors=True).reshape(-1, 3)
    if len(t):
        x = ctx.proj.to_view(t)[:, 0]
        x = x[np.isfinite(x)]
        if len(x):
            xs.append(float(x.max()))
    return max(xs) if xs else 0.0


def level_marks(ctx) -> None:
    """Sections and elevations: right of the drawing, a line long enough for its label, a filled down-pointing
    triangle and "+3.00 Eaves" for each level, relative to the scene's floor level (scene.floor_level: "±0.00
    Ground", the datum the sheet's note gives). Levels closer on paper than LEVEL_ROOM go into columns side by side,
    so no label meets another or another level's line."""
    if not _looks_level(ctx):
        return
    lv = levels(ctx)
    if not lv:
        return
    hw, h = LEVEL_TRI
    ax, ay = float(ctx.proj.anchor[0]), float(ctx.proj.anchor[1])
    base = ctx.scene.lowest_base
    if not math.isfinite(base):
        base = lv[0][0]
    rows = []
    for z, name in lv:
        y = float(ctx.to_view(np.array([ax, ay, z]))[0, 1])
        if math.isfinite(y):
            dz = z - base
            style = settings.dims()
            zero = abs(dz) * style.per_m < 0.5
            rows.append((y, f"{'±' + fmt_m(0.0) if zero else style.text(dz, sign=True)} {name}"))
    if not rows:
        return
    length = max(LEVEL_LEN, 3.0 + hw + 1.5 + max(_text_w(t, DIM_TEXT) for _y, t in rows) + 1.0)
    x_base = _right_edge(ctx) + LEVEL_GAP
    last: list = []  # the last level's y in each column
    for y, text in sorted(rows):
        col = next((i for i, ly in enumerate(last) if y - ly >= LEVEL_ROOM), None)
        if col is None:
            col = len(last)
            last.append(y)
        else:
            last[col] = y
        x0 = x_base + col * (length + LEVEL_COL_GAP)
        tx = x0 + 3.0
        ctx.drawing.line("dim", [(x0, y), (x0 + length, y)])
        ctx.drawing.fill("dim", [[(tx, y), (tx + hw, y + h), (tx - hw, y + h)]])
        ctx.drawing.text("dim", (tx + hw + 1.5, y + 0.6), text, DIM_TEXT, align="left", valign="bottom")


# ---- the model's own dimensions ---------------------------------------------------------------------------------------

def _owner_key(owner):
    try:
        return str(owner[0]), int(owner[1])
    except (TypeError, ValueError, IndexError, KeyError):
        return None


def model_dimensions(ctx) -> None:
    """prj.dimensions lying in the view plane (a -> b and the offset square to the look, within 1e-3); for a section
    only on its kept side, for a plan only with both ends at or below the cut; for a selection only those of its items.
    Text from dimensions.dimension_text."""
    if not ctx.scene.items:
        return
    look = np.asarray(getattr(ctx.proj, "look", (0.0, 0.0, -1.0)), float).reshape(3)
    keys = {it.key for it in ctx.scene.items}
    picked = ctx.spec.items is not None
    clip = ctx.clip if ctx.spec.kind == "section" else None
    cut_z, style = None, settings.dims()
    if ctx.clip is not None and _looks_down(ctx):
        try:
            cut_z = float(np.asarray(ctx.clip[0], float).reshape(3)[2])
        except (TypeError, ValueError):
            cut_z = None
    for d in list(getattr(ctx.project, "dimensions", None) or []):
        try:
            a, b, o = (np.asarray(d[n], float).reshape(3) for n in ("a", "b", "offset"))
            chosen = dimension_style.of(ctx.project, d)
            text = dimension_style.text(ctx.project, d)
            if not style.is_default and not {"unit", "decimals"} & set(d.get("style") or ()) \
                    and d.get("kind") != "angle":
                text = str(d.get("text") or "<>").replace("<>", style.text(_dims.length(d)))
            rgb = rgb_of(chosen["colour"]) if chosen.get("colour") else INK
            owner = d.get("owner")
        except Exception:
            continue
        if not (np.isfinite(a).all() and np.isfinite(b).all() and np.isfinite(o).all()):
            continue
        if picked and (not owner or _owner_key(owner) not in keys):
            continue
        u = _unit(b - a)
        if u is None or abs(float(u @ look)) >= 1e-3:
            continue
        uo = _unit(o)
        if uo is not None and abs(float(uo @ look)) >= 1e-3:
            continue
        if cut_z is not None and (a[2] > cut_z + 1e-6 or b[2] > cut_z + 1e-6):
            continue
        if clip is not None:
            origin, normal = np.asarray(clip[0], float), np.asarray(clip[1], float)
            if float((a - origin) @ normal) < -1e-6 or float((b - origin) @ normal) < -1e-6:
                continue
        pa, pb, qa, qb = ctx.to_view(np.array([a, b, a + o, b + o]))
        off = qa - pa
        dim = arrow_dimension(qa, qb, off, text, rgb, feet=(pa, pb), own_text=bool(d.get("text")), look=chosen)
        ctx.drawing.extend(dim)
        length = float(np.linalg.norm(off))
        if length > EXT_GAP:
            un = off / length
            for p, q in ((pa, qa), (pb, qb)):
                ext = ctx.drawing.line("dim", [p + un * EXT_GAP, q + un * EXT_OVER], rgb=rgb)
                if ext is not None and dim.prims:
                    ext.dim = dim.prims[0].dim


# ---- doors ------------------------------------------------------------------------------------------------------------

def door_swing(drawing, hinge, closed_dir, open_dir, width_mm) -> None:
    """An open door (view mm): the leaf on "outline" from the hinge along open_dir, and its swing on "detail", a
    quarter arc from the leaf's tip to hinge + closed_dir * width_mm."""
    try:
        h, w = _v2(hinge), float(width_mm)
    except (TypeError, ValueError):
        return
    c, o = _unit(_v2(closed_dir)), _unit(_v2(open_dir))
    if c is None or o is None or not (np.isfinite(h).all() and math.isfinite(w) and w > 0):
        return
    drawing.line("outline", [h, h + o * w])
    a0 = math.atan2(o[1], o[0])
    da = (math.atan2(c[1], c[0]) - a0 + math.pi) % (2 * math.pi) - math.pi
    t = a0 + da * np.linspace(0.0, 1.0, ARC_STEPS + 1)
    drawing.line("detail", h + w * np.column_stack([np.cos(t), np.sin(t)]))


def _opens_to(mid, n, footprints) -> float:
    """+1 when the building's inside is on the n side of the door, -1 on the other side (+1 when it can't tell)."""
    pp, pm = Point(*(mid + n * DOOR_PROBE)), Point(*(mid - n * DOOR_PROBE))
    for f in footprints:
        try:
            ip, im = f.contains(pp), f.contains(pm)
        except Exception:
            continue
        if ip != im:
            return 1.0 if ip else -1.0
    return 1.0


def _main_axis(xy) -> np.ndarray | None:
    """The direction of the longer side of the points' minimum rotated rectangle (the wall a door stands in)."""
    if len(xy) < 2:
        return None
    try:
        r = shapely.minimum_rotated_rectangle(shapely.multipoints(xy))
        c = shapely.get_coordinates(r)
    except Exception:
        return None
    if r.geom_type == "Polygon" and len(c) >= 3:
        e1, e2 = c[1] - c[0], c[2] - c[1]
        return _unit(e1 if np.linalg.norm(e1) >= np.linalg.norm(e2) else e2)
    if len(c) >= 2:
        return _unit(c[-1] - c[0])
    return None


def _footprints(ctx) -> list:
    out = []
    for it in ctx.scene.items:
        if not it.door:
            out.extend(_polys(getattr(it, "footprint", None)))
    for b in getattr(ctx.project, "buildings", None) or []:  # the building a door stands in may not be in the view
        out.extend(_polys(getattr(b, "polygon", None)))
    return out


def door_swings(ctx) -> None:
    """Plans: each swing door's leaf and swing, opening into the building it stands in; hinge at the jamb with the
    smaller x (then y); double doors two half leaves; sliding doors, shutters and garage doors none (they keep their
    own geometry); the width in red when it fits the opening."""
    if not _looks_down(ctx):
        return
    doors = [it for it in ctx.scene.items if swings(it)]
    if not doors:
        return
    cut_z = float(np.asarray(ctx.clip[0], float).reshape(3)[2]) if ctx.clip is not None else None
    feet = _footprints(ctx)
    k = _k(ctx)
    for it in doors:
        design = str(it.door.get("design", "")) if isinstance(it.door, dict) else ""
        p = np.asarray(it.tris, float).reshape(-1, 3)
        p = p[np.isfinite(p).all(1)]
        if len(p) < 2:
            continue
        if cut_z is not None:
            zmin = float(p[:, 2].min())
            if zmin > cut_z + 1e-6 or cut_z - zmin > DOOR_REACH:
                continue
        xy = np.unique(p[:, :2], axis=0)
        axis = _main_axis(xy)
        if axis is None:
            continue
        c = xy.mean(axis=0)
        X = xy - c
        if axis[0] < -1e-9 or (abs(axis[0]) <= 1e-9 and axis[1] < 0):
            axis = -axis
        along = X @ axis
        width = float(np.ptp(along))
        if width < 1e-3:
            continue
        n = np.array([-axis[1], axis[0]])
        across = X @ n
        mid = c + axis * (along.min() + along.max()) / 2 + n * (across.min() + across.max()) / 2
        opens = n * _opens_to(mid, n, feet)
        face = mid + opens * float(np.ptp(across)) / 2  # the door's face on the side it opens to
        j1, j2 = face - axis * width / 2, face + axis * width / 2  # axis points +x (then +y): j1 is the hinge
        V = ctx.to_view(np.array([j1, j2, j1 + opens]))
        h1, h2 = V[0], V[1]
        cdir, odir = _unit(h2 - h1), _unit(V[2] - V[0])
        if cdir is None or odir is None:
            continue
        w = width * k
        if design == "door_double":
            door_swing(ctx.drawing, h1, cdir, odir, w / 2)
            door_swing(ctx.drawing, h2, -cdir, odir, w / 2)
            pos = (h1 + h2) / 2 + odir * w * 0.25
        else:
            door_swing(ctx.drawing, h1, cdir, odir, w)
            pos = h1 + (cdir + odir) * w * 0.4
        text = fmt_m(width)
        if _text_w(text, DOOR_TEXT) + TEXT_CLEAR <= w:
            ctx.drawing.text("dim", pos, text, DOOR_TEXT, rgb=RED)


# ---- what the built-in views call -------------------------------------------------------------------------------------

def _each(ctx, *fns) -> None:
    for fn in fns:
        try:
            fn(ctx)
        except Exception as e:  # an annotation that cannot be drawn is left out; the view still draws
            _scene.note(f"{getattr(fn, '__name__', 'annotation')} left out of the "
                        f"{getattr(ctx.spec, 'kind', '?')} view", e)


def _labels_without_sizes(ctx) -> None:
    building_labels(ctx, sizes=False)


def for_plan(ctx) -> None:
    """The model's own dimensions, then the chains (round them), building labels and door swings."""
    if getattr(ctx, "crop", None) is not None:  # a detail shows no chains round the design
        return _each(ctx, model_dimensions, building_labels, door_swings)
    _each(ctx, model_dimensions, plan_chains, building_labels, door_swings)


def for_side(ctx) -> None:
    """Sections and elevations: level marks and the model's own dimensions."""
    if getattr(ctx, "crop", None) is not None:
        return _each(ctx, model_dimensions)
    _each(ctx, level_marks, model_dimensions)


def for_site(ctx) -> None:
    """Site plans: building labels without sizes."""
    _each(ctx, _labels_without_sizes)
