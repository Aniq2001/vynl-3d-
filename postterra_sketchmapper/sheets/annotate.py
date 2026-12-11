"""Annotations of drawing sheets in the owner's floor-plan style (decision 4) (no Qt).

- Arrowed dimensions: a line with filled arrowheads (not ticks) and its text along it, on the outer side.
- Plan chains: along every side of a plan, outside it, a chain stopping at each corner seen from that side (and at
  every registered chain point), plus a total chain beyond it.
- Labels: building and room labels in red (name, area, L x W for rectangles); door widths in red.
- Level marks on sections and elevations; the model's own dimensions where they lie in the view plane.
- Door swings: an open leaf and its quarter arc.

Everything is drawn in view mm into ``ctx.drawing``; the sizes below are paper mm. Nothing here raises on odd input
(an empty scene, a degenerate footprint, a building with no roof): what cannot be drawn is skipped. ``for_plan``,
``for_side`` and ``for_site`` are what the built-in views call at the end of their builds.
"""
from __future__ import annotations

import math

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from .. import dimensions as _dims
from . import kinds
from .drawing import CHAR_W, INK, LINE_PITCH, RED, Drawing, Line, Text

# ---- sizes (paper mm) -------------------------------------------------------------------------------------------------
ARROW_LEN = 2.5
ARROW_HALF = 0.6
DIM_TEXT = 2.5
CHAIN_GAP = 8.0  # first chain from the outline
TOTAL_GAP = 6.0  # total chain beyond the first one
EXT_GAP = 1.5  # extension lines start this far off the outline ...
EXT_OVER = 1.5  # ... and run this far past their chain
MIN_STOP_GAP = 3.0  # stops closer than this along a side are one
MAX_STOPS = 40  # the gap grows until a side has at most this many stops

TEXT_OFF = 0.8  # between a dimension line and its text
PAST_END = 1.0  # between the far end and a text moved past it
ANGLE_SNAP = 1.0  # degrees: a dominant direction this close to the paper's axes is the axes
SIMPLIFY = 0.02  # corners this close to the line through their neighbours are none (cut loops along a wall)
SEEN_EPS = 0.01  # the outline is shrunk by this before rays are tested against its inside
LEVEL_GAP = 6.0  # level marks start this far right of the drawing
LEVEL_LEN = 14.0  # their line
LEVEL_TRI = (1.0, 1.6)  # their triangle: half width, height
DOOR_TEXT = 2.0
ARC_STEPS = 16  # a quarter arc as this many straight pieces

# ---- world sizes (m) --------------------------------------------------------------------------------------------------
LEVEL_MERGE = 0.05  # levels this close are one
MAX_LEVELS = 8
DOOR_PROBE = 0.3  # how far each side of a door the footprint is probed for the building's inside
DOOR_REACH = 3.0  # a door is on a plan when its bottom is at most this far below the cut (its own floor)
NO_SWING = ("door_sliding", "door_shutter", "door_garage")

_SIDES = (((1.0, 0.0), (0.0, 1.0)), ((1.0, 0.0), (0.0, -1.0)),  # top, bottom: (along, out) in the plan's own frame
          ((0.0, 1.0), (1.0, 0.0)), ((0.0, 1.0), (-1.0, 0.0)))  # right, left


def fmt_m(x: float) -> str:
    return f"{x:.2f}"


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


def _door_keys(ctx) -> set:
    return {it.key for it in ctx.scene.items if it.door}


# ---- arrowed dimensions -----------------------------------------------------------------------------------------------

def arrow_dimension(a, b, out, text, rgb=INK) -> Drawing:
    """A dimension a -> b (view mm): the line, two filled arrowheads whose tips touch a and b, and the text along it
    on the *out* side, reading from the bottom or the right. A span too short for its text and two arrowheads has
    its text just past the far end (b)."""
    d = Drawing()
    a, b = _v2(a), _v2(b)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return d
    u = _unit(b - a)
    if u is None:
        return d
    span = float(np.linalg.norm(b - a))
    n = np.array([-u[1], u[0]])
    o = np.asarray(out, float).reshape(2)
    o = _unit(o - u * float(o @ u)) if np.isfinite(o).all() else None
    o = n if o is None else o
    d.line("dim", [a, b], rgb=rgb)
    for tip, back in ((a, u), (b, -u)):
        base = tip + back * ARROW_LEN
        d.fill("dim", [[tip, base + n * ARROW_HALF, base - n * ARROW_HALF]], rgb=rgb)
    text = str(text or "")
    if not text:
        return d
    ang = math.degrees(math.atan2(u[1], u[0]))
    if ang > 90.0 + 1e-9:
        ang -= 180.0
    elif ang <= -90.0 + 1e-9:
        ang += 180.0
    th = math.radians(ang)
    along, up = np.array([math.cos(th), math.sin(th)]), np.array([-math.sin(th), math.cos(th)])
    side = 1.0 if float(o @ up) >= 0 else -1.0
    valign = "bottom" if side > 0 else "top"
    width = max(len(r) for r in text.split("\n")) * CHAR_W * DIM_TEXT
    if span >= width + 2 * ARROW_LEN:
        pos, align = (a + b) / 2 + up * side * TEXT_OFF, "center"
    else:
        pos = b + u * PAST_END + up * side * TEXT_OFF
        align = "left" if float(along @ u) > 0 else "right"
    d.text("dim", pos, text, DIM_TEXT, ang, align, valign, rgb)
    return d


# ---- chains around plans ----------------------------------------------------------------------------------------------

def plan_outline(ctx):
    """The union of the building footprints and the cut regions in view mm (doors left out), corners on straight
    walls dropped; None when there is nothing."""
    doors = _door_keys(ctx)
    parts = []
    for it in ctx.scene.items:
        if it.door or getattr(it, "footprint", None) is None:
            continue
        parts.extend(_view_poly(ctx, it.footprint))
    if ctx.cut is not None:
        for r in ctx.cut.regions:
            if r.key not in doors:
                parts.extend(_polys(r.polygon))
    if not parts:
        return None
    try:
        u = unary_union(parts).simplify(SIMPLIFY, preserve_topology=True)
    except Exception:
        return None
    ps = _polys(u)
    return unary_union(ps) if ps else None


def dominant_angle(outline) -> float:
    """Degrees in (-45, 45]: the outline edges' length-weighted direction modulo 90°, 0 within ANGLE_SNAP of it."""
    sx = sy = 0.0
    for p in _polys(outline):
        for ring in (p.exterior, *p.interiors):
            c = np.asarray(ring.coords, float)[:, :2]
            dv = np.diff(c, axis=0)
            length = np.hypot(dv[:, 0], dv[:, 1])
            th = 4.0 * np.arctan2(dv[:, 1], dv[:, 0])
            sx += float((length * np.cos(th)).sum())
            sy += float((length * np.sin(th)).sum())
    if math.hypot(sx, sy) < 1e-12:
        return 0.0
    a = math.degrees(math.atan2(sy, sx)) / 4.0
    return 0.0 if abs(a) < ANGLE_SNAP else a


def _corners(poly) -> np.ndarray:
    out = []
    for p in _polys(poly):
        for ring in (p.exterior, *p.interiors):
            out.append(np.asarray(ring.coords, float)[:-1, :2])
    return np.concatenate(out) if out else np.zeros((0, 2))


def merge_stops(vals, feet, gap: float) -> tuple[list, list]:
    """Stops along a side, sorted, closer than *gap* merged into the first of them; the first and the last stop are
    always kept (the last one moves to the far end). feet: how far out the outline reaches at each stop (the
    largest of those merged)."""
    order = np.argsort(vals, kind="stable")
    v, f = np.asarray(vals, float)[order], np.asarray(feet, float)[order]
    ks, kf = [float(v[0])], [float(f[0])]
    for x, y in zip(v[1:], f[1:]):
        if x - ks[-1] >= gap:
            ks.append(float(x))
            kf.append(float(y))
        else:
            kf[-1] = max(kf[-1], float(y))
    if v[-1] - ks[-1] > 1e-9:
        if len(ks) == 1:
            ks.append(float(v[-1]))
            kf.append(float(f[-1]))
        else:
            ks[-1] = float(v[-1])
    return ks, kf


def _foot(local, s: float, A, O, lo: float, hi: float, W: float) -> float:
    """How far out (along O) the outline reaches at s along A; W when the line misses it."""
    try:
        line = LineString([A * s + O * (lo - 1.0), A * s + O * (hi + 1.0)])
        c = shapely.get_coordinates(line.intersection(local))
    except Exception:
        return W
    return float((c @ O).max()) if len(c) else W


def plan_chains(ctx) -> None:
    """Arrowed chains along every side of a plan, CHAIN_GAP outside the outline, and a total chain TOTAL_GAP beyond
    it; extension lines from EXT_GAP off the outline to EXT_OVER past their chain. All on "dim"."""
    if not _looks_down(ctx):
        return
    outline = plan_outline(ctx)
    if outline is None:
        return
    alpha = dominant_angle(outline)
    R = _rot(alpha)  # the plan's own frame -> view mm
    local = affinity.rotate(outline, -alpha, origin=(0, 0)) if alpha else outline
    C = _corners(local)
    if len(C) < 2:
        return
    allc = shapely.get_coordinates(local)
    try:
        shrunk = local.buffer(-SEEN_EPS)
    except Exception:
        shrunk = None
    if shrunk is not None and not shrunk.is_empty:
        shapely.prepare(shrunk)
    else:
        shrunk = None
    P = kinds.chain_points(ctx)
    P = ctx.to_view(P) @ R if len(P) else np.zeros((0, 2))  # rows times R = R.T applied: view -> the plan's frame
    P = P[np.isfinite(P).all(1)]
    k = _k(ctx)
    reach = float(np.ptp(allc, axis=0).max()) + 10.0
    for along, out in _SIDES:
        A, O = np.array(along), np.array(out)
        s_all, w_all = allc @ A, allc @ O
        s0, s1, W = float(s_all.min()), float(s_all.max()), float(w_all.max())
        if s1 - s0 < 1e-6:
            continue
        if shrunk is not None:
            rays = shapely.linestrings(np.stack([C, C + O * reach], axis=1))
            seen = ~shapely.intersects(rays, shrunk)
        else:
            seen = np.ones(len(C), bool)
        vals, feet = list(C[seen] @ A), list(C[seen] @ O)
        for s in (P @ A if len(P) else ()):
            if s0 - 1e-6 <= s <= s1 + 1e-6:
                vals.append(float(s))
                feet.append(_foot(local, float(s), A, O, float(w_all.min()), W, W))
        if len(vals) < 2:
            continue
        gap = MIN_STOP_GAP
        for _ in range(200):
            ks, kf = merge_stops(vals, feet, gap)
            if len(ks) <= MAX_STOPS:
                break
            gap *= 1.25
        _draw_chain(ctx.drawing, ks, kf, W, A, O, R, k)


def _clear_of(dim: Drawing, placed: list) -> None:
    """When the text of *dim* overlaps a text already placed on its chain, mirror it to the line's other side (the
    inner side, between the chain and the outline) if that side is clear; then add its box to *placed*."""
    t = next((p for p in dim.prims if isinstance(p, Text)), None)
    if t is None:
        return
    box = Polygon(t.corners())
    if any(box.intersection(q).area > 1e-3 for q in placed):
        line = next(p for p in dim.prims if isinstance(p, Line))
        th = math.radians(t.angle)
        up = np.array([-math.sin(th), math.cos(th)])
        pos = t.pos - 2.0 * up * float((t.pos - line.pts[0]) @ up)
        valign = "top" if t.valign == "bottom" else "bottom"
        moved = Text(t.cls, pos, t.text, t.height, t.angle, t.align, valign, t.rgb, t.bold)
        mbox = Polygon(moved.corners())
        if not any(mbox.intersection(q).area > 1e-3 for q in placed):
            t.pos, t.valign, box = moved.pos, valign, mbox
    placed.append(box)


def _draw_chain(drawing, ks, kf, W, A, O, R, k) -> None:
    wc, wt = W + CHAIN_GAP, W + CHAIN_GAP + TOTAL_GAP
    out = R @ O

    def at(s, w):
        return R @ (A * s + O * w)

    placed: list = []
    for s, t in zip(ks[:-1], ks[1:]):
        dim = arrow_dimension(at(s, wc), at(t, wc), out, fmt_m((t - s) / k))
        _clear_of(dim, placed)
        drawing.extend(dim)
    drawing.extend(arrow_dimension(at(ks[0], wt), at(ks[-1], wt), out, fmt_m((ks[-1] - ks[0]) / k)))
    last = len(ks) - 1
    for i, (s, f) in enumerate(zip(ks, kf)):
        top = (wt if i in (0, last) else wc) + EXT_OVER
        start = min(f, W) + EXT_GAP
        if top > start:
            drawing.line("dim", [at(s, start), at(s, top)])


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
            rows.append((f"{area:.2f} m²", False))
    except (TypeError, ValueError):
        pass
    try:
        if size is not None:
            L, W = float(size[0]), float(size[1])
            if math.isfinite(L) and math.isfinite(W):
                rows.append((f"{L:.2f} × {W:.2f}", False))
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
    """(z, name) of a building's top: a ridged roof's eaves + rise, else top_z, else its roof piece's top."""
    piece = getattr(b, "roof", None)
    spec = getattr(piece, "spec", None)
    kind = str(getattr(spec, "kind", "") or "")
    name = "Top" if kind == "flat" else "Ridge"
    rise = getattr(spec, "rise", None)
    if piece is not None and kind != "flat" and rise is not None:
        try:
            z = float(piece.eave) + float(rise)
            if math.isfinite(z) and float(rise) > 0:
                return z, name
        except (TypeError, ValueError):
            pass
    if getattr(b, "top_z", None) is not None:
        return float(b.top_z), name
    if piece is not None:
        try:
            return float(piece.top()), name
        except Exception:
            return None
    return None


def levels(ctx) -> list:
    """[(z, name)] low to high: each building's base "Ground", eaves "Eaves" and ridge "Ridge"; the models' lowest
    point "Ground" and highest "Top"; merged within LEVEL_MERGE (the building's name wins), at most MAX_LEVELS."""
    bmap = {b.id: b for b in getattr(ctx.project, "buildings", None) or []}
    cand = []  # (z, priority, name)
    zs = []
    for it in ctx.scene.items:
        if it.door:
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
                zs += [float(z.min()), float(z.max())]
    if zs:
        cand += [(min(zs), 0, "Ground"), (max(zs), 3, "Top")]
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
    """Sections and elevations: right of the drawing, a short line, a filled down-pointing triangle and "+3.00 Eaves"
    for each level, relative to the lowest ("±0.00 Ground")."""
    if not _looks_level(ctx):
        return
    lv = levels(ctx)
    if not lv:
        return
    x0 = _right_edge(ctx) + LEVEL_GAP
    tx = x0 + 3.0
    hw, h = LEVEL_TRI
    ax, ay = float(ctx.proj.anchor[0]), float(ctx.proj.anchor[1])
    base = lv[0][0]
    for z, name in lv:
        y = float(ctx.to_view(np.array([ax, ay, z]))[0, 1])
        if not math.isfinite(y):
            continue
        ctx.drawing.line("dim", [(x0, y), (x0 + LEVEL_LEN, y)])
        ctx.drawing.fill("dim", [[(tx, y), (tx + hw, y + h), (tx - hw, y + h)]])
        dz = z - base
        text = f"±0.00 {name}" if abs(dz) < 0.005 else f"{dz:+.2f} {name}"
        ctx.drawing.text("dim", (tx + hw + 1.5, y + 0.6), text, DIM_TEXT, align="left", valign="bottom")


# ---- the model's own dimensions ---------------------------------------------------------------------------------------

def model_dimensions(ctx) -> None:
    """prj.dimensions lying in the view plane (a -> b and the offset square to the look, within 1e-3), for a section
    only on its kept side; for a selection only those of its items. Text from dimensions.dimension_text."""
    if not ctx.scene.items:
        return
    look = np.asarray(getattr(ctx.proj, "look", (0.0, 0.0, -1.0)), float).reshape(3)
    keys = {it.key for it in ctx.scene.items}
    picked = ctx.spec.items is not None
    clip = ctx.clip if ctx.spec.kind == "section" else None
    for d in list(getattr(ctx.project, "dimensions", None) or []):
        try:
            a, b, o = (np.asarray(d[n], float).reshape(3) for n in ("a", "b", "offset"))
            owner = d.get("owner")
            text = _dims.dimension_text(d)
        except Exception:
            continue
        if not (np.isfinite(a).all() and np.isfinite(b).all() and np.isfinite(o).all()):
            continue
        if picked and (not owner or (str(owner[0]), int(owner[1])) not in keys):
            continue
        u = _unit(b - a)
        if u is None or abs(float(u @ look)) >= 1e-3:
            continue
        uo = _unit(o)
        if uo is not None and abs(float(uo @ look)) >= 1e-3:
            continue
        if clip is not None:
            origin, normal = np.asarray(clip[0], float), np.asarray(clip[1], float)
            if float((a - origin) @ normal) < -1e-6 or float((b - origin) @ normal) < -1e-6:
                continue
        pa, pb, qa, qb = ctx.to_view(np.array([a, b, a + o, b + o]))
        off = qa - pa
        ctx.drawing.extend(arrow_dimension(qa, qb, off, text))
        length = float(np.linalg.norm(off))
        if length > EXT_GAP:
            un = off / length
            for p, q in ((pa, qa), (pb, qb)):
                ctx.drawing.line("dim", [p + un * EXT_GAP, q + un * EXT_OVER])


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
    """Plans: each door's leaf and swing, opening into the building it stands in; hinge at the jamb with the smaller
    x (then y); double doors two half leaves, sliding doors, shutters and garage doors none; the width in red."""
    if not _looks_down(ctx):
        return
    doors = [it for it in ctx.scene.items if it.door]
    if not doors:
        return
    cut_z = float(np.asarray(ctx.clip[0], float).reshape(3)[2]) if ctx.clip is not None else None
    feet = _footprints(ctx)
    k = _k(ctx)
    for it in doors:
        design = str(it.door.get("design", "")) if isinstance(it.door, dict) else ""
        if design in NO_SWING:
            continue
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
        ctx.drawing.text("dim", pos, fmt_m(width), DOOR_TEXT, rgb=RED)


# ---- what the built-in views call -------------------------------------------------------------------------------------

def _each(ctx, *fns) -> None:
    for fn in fns:
        try:
            fn(ctx)
        except Exception:
            pass  # an annotation that cannot be drawn is left out; the view still draws


def for_plan(ctx) -> None:
    """Chains, building labels, door swings and the model's own dimensions."""
    _each(ctx, plan_chains, building_labels, door_swings, model_dimensions)


def for_side(ctx) -> None:
    """Sections and elevations: level marks and the model's own dimensions."""
    _each(ctx, level_marks, model_dimensions)


def for_site(ctx) -> None:
    """Site plans: building labels without sizes."""
    _each(ctx, lambda c: building_labels(c, sizes=False))
