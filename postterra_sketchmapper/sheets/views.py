"""The four built-in view kinds of drawing sheets: plan, section, elevation and site plan (no Qt).

Each kind is registered with kinds.register_view_kind when the sheets package is imported. A view's lines come from
one hidden-line call (linework.hidden_spans) over every item's feature edges, classed once (edges.edge_classes):
outline where the surface turns away, detail where it carries on; hidden parts are drawn only with
options["hidden"]. Cut faces (kinds.build_view computes the cut) are solid grey for walls and 45 degree hatching for
anything thicker, except a typed building's: it is a massing solid with no walls (real walls come from Rooms and
models), so it shows its cut outline only. Draw order: fills, hatch, detail, outline, hidden, cut; then the
annotations (annotate.for_plan, for_side, for_site at the end of each build), then contributors.

Options read from ViewSpec.options:
- plan: "cut_above" (m above the lowest base, default 1.2), "hidden".
- section: "origin" and "normal" (the Section tool's plane; the normal is made level) or "side" (N, E, S, W: the
  way the viewer looks, default N) and "offset" (m along that way from the middle of the design, default 0);
  "hidden".
- elevation: "side" (N, E, S, W: the face drawn, default S; the "N" elevation is seen by a viewer standing north
  and looking south, with north turned by the project's location), "hidden".
- site: "hidden".
- plan and section: "hatch" (a name of hatches.NAMES, default the 45 degree lines) and "hatch_walls" (thin walls
  hatched too, not solid grey); section and elevation: "earth" (the ground hatched under its line).
- plan and site: "sections" (section marks) and "grid" (coordinate grid), drawn by marks.py.
- all: "labels" (the model's own text labels, notes.model_labels); "turn" (degrees counter-clockwise, details.py).
Hatches by material, tag or group (hatchrules.py) come before "hatch".
"""
from __future__ import annotations

import math

import numpy as np
import shapely
from shapely.geometry import LineString
from shapely.geometry import box as _box

from .. import geo
from . import annotate, details, hatches, hatchrules, kinds, linework, section
from .drawing import POCHE, Line
from .edges import DETAIL, EdgeSet, edge_classes
from .model import SIDES

CUT_ABOVE = 1.2  # m above the lowest base: a ground floor plan
HATCH_SPACING = 1.5  # mm between the 45 degree lines of a thick cut
EARTH_DEEP = 6.0  # mm of earth drawn under the ground line
GROUND_PAST = 2.0  # m the ground line runs past both ends of the design
RECT_PAD = 1.0  # mm round the frame handed to the hidden-line engine
UNDER_CUT = 0.05  # mm: a seen span this far inside a cut face lies under the cut material (hidden)
SIDE_NAMES = {"N": "NORTH", "E": "EAST", "S": "SOUTH", "W": "WEST"}


# ---- small helpers --------------------------------------------------------------------------------------------------

def _num(v, default: float) -> float:
    if isinstance(v, bool):
        return default
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def _side(spec, default: str) -> str:
    s = spec.options.get("side", default)
    return s if s in SIDES else default


def _hidden_wanted(spec) -> bool:
    return bool(spec.options.get("hidden", False))


def _finite(pts) -> np.ndarray:
    """(N, 3) points without the rows that have a NaN or an infinity (a geometry source may hand those in)."""
    p = np.asarray(pts, float).reshape(-1, 3)
    return p[np.isfinite(p).all(axis=1)]


def _bounds(parts):
    p = _finite(np.concatenate([np.asarray(t, float).reshape(-1, 3) for t in parts])) if parts else np.zeros((0, 3))
    if len(p) == 0:
        return None
    return p.min(0), p.max(0)


def _middle(sc, with_ground: bool = False) -> np.ndarray:
    """The middle of the scene's bounds (items; the ground too when asked or when there are no items), else 0."""
    b = _bounds([i.tris for i in sc.items] + ([g.tris for g in sc.ground] if with_ground else []))
    if b is None:
        b = _bounds([g.tris for g in sc.ground])
    return np.zeros(3) if b is None else (b[0] + b[1]) / 2


def _facing(prj, side: str) -> np.ndarray:
    """World XY unit vector of a compass side, with north turned by the project's location."""
    loc = getattr(prj, "location", None)
    turn = _num(getattr(loc, "north", 0.0), 0.0)
    n = np.array(geo.unturn_xy(0.0, 1.0, turn), float)
    e = np.array(geo.unturn_xy(1.0, 0.0, turn), float)
    return {"N": n, "S": -n, "E": e, "W": -e}[side]


def _frame(proj, pts) -> tuple:
    v = proj.to_view(_finite(pts))
    if len(v) == 0:
        return -RECT_PAD, -RECT_PAD, RECT_PAD, RECT_PAD
    lo, hi = v.min(0) - RECT_PAD, v.max(0) + RECT_PAD
    return float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])


def _all_tris(items) -> np.ndarray:
    parts = [i.tris for i in items if len(i.tris)]
    return np.concatenate(parts) if parts else np.zeros((0, 3, 3))


# ---- drawing pieces -------------------------------------------------------------------------------------------------

def _massing(key) -> bool:
    """A typed building's region: a massing solid, drawn as its cut outline only (no poché, no hatching)."""
    return isinstance(key, tuple) and key[:1] == ("b",)


def _tags(ctx) -> dict:
    return {i.key: i.tag for i in ctx.scene.items}


def _cut_faces(ctx) -> None:
    """Walls (thin regions) solid grey, thicker cuts hatched at 45 degrees; all on the hatch class. Typed buildings'
    regions are left white (_massing): a hatched block would cover the room walls drawn inside it."""
    cut = ctx.cut
    if cut is None or not cut.regions:
        return
    mass: dict = {}  # tag -> polygons
    ruled: dict = {}  # (hatch, tag) -> polygons: what the project's hatch rules say (hatchrules.py)
    name, walls = ctx.spec.options.get("hatch"), bool(ctx.spec.options.get("hatch_walls"))
    tags = _tags(ctx)
    finder, items = hatchrules.Finder(ctx), {i.key: i for i in ctx.scene.items}
    regions = [(r, r.polygon) for r in cut.regions]
    if ctx.crop is not None:  # a detail: only what is in it
        regions = [(r, q) for r, p in regions for q in hatches.valid([p.intersection(ctx.crop)])]
    if finder.rules:
        regions, all_regions = [], regions
        for r, poly in all_regions:
            parts = finder.parts(items[r.key]) if r.key in items else []
            got, left = hatchrules.split(poly, parts) if parts else ([], [poly])
            for hatch, polys in got:
                ruled.setdefault((hatch, tags.get(r.key)), []).extend(polys)
            regions += [(r, p) for p in left]
    for r, poly in regions:
        if _massing(r.key):
            continue
        if r.thin and not walls:
            rings = [np.asarray(poly.exterior.coords, float)] + [np.asarray(h.coords, float) for h in poly.interiors]
            f = ctx.drawing.fill("hatch", rings, POCHE)
            if f is not None:
                f.tag = tags.get(r.key)
        else:
            mass.setdefault(tags.get(r.key), []).append(poly)
    for hatch, tag, polys in [(name, t, p) for t, p in mass.items()] + [(h, t, p) for (h, t), p in ruled.items()]:
        for line in hatches.lines(hatch, polys, HATCH_SPACING):
            got = ctx.drawing.line("hatch", line)
            if got is not None:
                got.tag = tag


def _cut_lines(ctx) -> None:
    if ctx.cut is not None:
        tags, keys = _tags(ctx), ctx.cut.keys
        for i, line in enumerate(ctx.cut.lines):
            got = ctx.drawing.line("cut", line)
            if got is not None and i < len(keys):
                got.tag = tags.get(keys[i])


def _under_cut(ctx):
    """The cut faces shrunk by UNDER_CUT (view mm, prepared), or None when the view cuts nothing. Clipping leaves
    each solid open at the plane, so the engine sees into it: whatever is drawn inside a cut face lies under it."""
    cut = ctx.cut
    if cut is None or not cut.regions:
        return None
    u = shapely.union_all([r.polygon for r in cut.regions]).buffer(-UNDER_CUT)
    if u.is_empty:
        return None
    shapely.prepare(u)
    return u


def _pieces(src, geoms, va, vb, min_len) -> tuple:
    """(span index, t0, t1) of every line piece (at least min_len mm) of geoms[i], each a part of span src[i]."""
    parts, which = shapely.get_parts(geoms, return_index=True)
    ok = (shapely.get_type_id(parts) == 1) & (shapely.length(parts) >= min_len)
    parts, s = parts[ok], np.asarray(src)[which[ok]]
    if len(parts) == 0:
        return np.zeros(0, np.int64), np.zeros(0), np.zeros(0)
    p0 = shapely.get_coordinates(shapely.get_point(parts, 0))
    p1 = shapely.get_coordinates(shapely.get_point(parts, -1))
    d = vb[s] - va[s]
    dd = (d * d).sum(1)
    t0 = np.clip(((p0 - va[s]) * d).sum(1) / dd, 0.0, 1.0)
    t1 = np.clip(((p1 - va[s]) * d).sum(1) / dd, 0.0, 1.0)
    return s, np.minimum(t0, t1), np.maximum(t0, t1)


def _edge_lines(ctx, items, extra_detail=None) -> None:
    """Every item's feature edges (plus extra_detail (M, 2, 3), always detail) through one hidden-line call; the
    spans drawn detail, outline, then hidden (only with options["hidden"]), and recorded in ctx.segments. The
    parts of seen spans that lie inside a cut face are under the cut material: they count as hidden."""
    proj = ctx.proj
    es = EdgeSet.concat([i.edges for i in items])
    E = np.stack([es.a, es.b], axis=1) if len(es) else np.zeros((0, 2, 3))
    detail = edge_classes(es, proj.look) == DETAIL
    tags = [i.tag for i in items] + [ctx.scene.ground[0].tag if len(ctx.scene.ground) else None]
    owner = np.repeat(np.arange(len(items)), [len(i.edges) for i in items])
    if extra_detail is not None and len(extra_detail):
        E = np.concatenate([E, np.asarray(extra_detail, float).reshape(-1, 2, 3)])
        detail = np.concatenate([detail, np.ones(len(extra_detail), bool)])
        owner = np.concatenate([owner, np.full(len(extra_detail), len(items))])
    if len(E) == 0:
        return
    tris = _all_tris(items)
    rect = _frame(proj, np.concatenate([tris.reshape(-1, 3), E.reshape(-1, 3)]))
    if ctx.crop is not None:  # a detail: nothing outside it is worked out
        b = ctx.crop.bounds
        rect = (max(rect[0], b[0]), max(rect[1], b[1]), min(rect[2], b[2]), min(rect[3], b[3]))
        if rect[2] - rect[0] < 0.01 or rect[3] - rect[1] < 0.01:
            return
    sp = linework.hidden_spans(tris, E, proj, rect, ctx.clip)
    if len(sp) == 0:
        return
    idx = sp[:, 0].astype(np.int64)
    a, b = E[idx, 0], E[idx, 1]
    wa, wb = a + (b - a) * sp[:, 1:2], a + (b - a) * sp[:, 2:3]
    va, vb = proj.to_view(wa), proj.to_view(wb)
    seen = sp[:, 3] > 0.5
    # rows (span, t0, t1, seen): whole spans, except seen ones crossing a cut face, which are split there
    whole = np.ones(len(sp), bool)
    rows = []
    under = _under_cut(ctx)
    if under is not None and seen.any():
        vis = np.flatnonzero(seen)
        lines = shapely.linestrings(np.stack([va[vis], vb[vis]], axis=1))
        hit = shapely.intersects(lines, under)
        if hit.any():
            src, lines = vis[hit], lines[hit]
            whole[src] = False
            # stubs left in the UNDER_CUT band at a cut face's edge lie under its cut line: not drawn
            rows.append((*_pieces(src, shapely.difference(lines, under), va, vb, 2 * UNDER_CUT), True))
            rows.append((*_pieces(src, shapely.intersection(lines, under), va, vb, linework.MIN_LEN), False))
    w = np.flatnonzero(whole)
    rows.insert(0, (w, np.zeros(len(w)), np.ones(len(w)), None))
    s = np.concatenate([r[0] for r in rows])
    t0 = np.concatenate([r[1] for r in rows])[:, None]
    t1 = np.concatenate([r[2] for r in rows])[:, None]
    shown = np.concatenate([seen[r[0]] if r[3] is None else np.full(len(r[0]), r[3]) for r in rows])
    pa, pb = va[s] + (vb[s] - va[s]) * t0, va[s] + (vb[s] - va[s]) * t1
    qa, qb = wa[s] + (wb[s] - wa[s]) * t0, wa[s] + (wb[s] - wa[s]) * t1
    groups = [("detail", shown & detail[idx[s]]), ("outline", shown & ~detail[idx[s]])]
    if _hidden_wanted(ctx.spec):
        groups.append(("hidden", ~shown))
    prims, segs = ctx.drawing.prims, ctx.segments
    for cls, sel in groups:
        for i in np.flatnonzero(sel):
            prims.append(Line(cls, np.array([pa[i], pb[i]]), tag=tags[owner[idx[s[i]]]]))
            segs.append((cls, qa[i], qb[i]))


def _clip_x(pts, x0, x1) -> list:
    """The parts of a view-mm polyline with x0 <= x <= x1."""
    pts = np.asarray(pts, float)
    if len(pts) < 2:
        return []
    lo, hi = pts[:, 1].min() - 1.0, pts[:, 1].max() + 1.0
    got = LineString(pts).intersection(_box(x0, lo, x1, hi))
    return [np.asarray(g.coords, float) for g in shapely.get_parts(got)
            if g.geom_type == "LineString" and g.length > 0]


def _ground_piece(ctx, piece) -> bool:
    """One run of the ground line, with the earth under it when options["earth"]."""
    if ctx.drawing.line("cut", piece) is None:
        return False
    if ctx.spec.options.get("earth"):
        band = shapely.union_all([shapely.Polygon([a, b, b - (0.0, EARTH_DEEP), a - (0.0, EARTH_DEEP)])
                                  for a, b in zip(piece[:-1], piece[1:]) if abs(a[0] - b[0]) > 1e-6], grid_size=1e-6)
        for line in hatches.lines("earth", [p for p in shapely.get_parts(band) if p.geom_type == "Polygon"]):
            ctx.drawing.line("hatch", line)
    return True


def _ground_line(ctx, origin, normal, extent_tris) -> None:
    """The terrain's cut by the plane (origin, normal), kept to the design's width plus GROUND_PAST either side;
    without terrain there, a straight line at the lowest base. Class cut."""
    proj, sc = ctx.proj, ctx.scene
    v = proj.to_view(_finite(extent_tris))
    if len(v) == 0:
        return
    x0, x1 = float(v[:, 0].min()) - GROUND_PAST * proj.k, float(v[:, 0].max()) + GROUND_PAST * proj.k
    drew = False
    for g in sc.ground:
        segs = section.plane_segments(g.tris, origin, normal)
        if len(segs) == 0:
            continue
        loops, opens = section.chain_loops(segs)
        for chain in [np.vstack([lp, lp[:1]]) for lp in loops] + list(opens):
            for piece in _clip_x(proj.to_view(chain), x0, x1):
                drew = _ground_piece(ctx, piece) or drew
    if not drew:
        y = float(proj.to_view(np.array([[*proj.anchor[:2], sc.lowest_base]]))[0, 1])
        _ground_piece(ctx, np.array([[x0, y], [x1, y]]))


# ---- plan -----------------------------------------------------------------------------------------------------------

def _cut_above(spec) -> float:
    return _num(spec.options.get("cut_above", CUT_ABOVE), CUT_ABOVE)


def _plan_setup(prj, spec, sc):
    z = sc.lowest_base + _cut_above(spec)
    mid = _middle(sc)
    proj = details.turned(linework.Projection.plan((mid[0], mid[1], z), spec.scale), details.turn(spec))
    return proj, ((0.0, 0.0, z), (0.0, 0.0, -1.0))


def _plan_build(ctx) -> None:
    # swing doors get swing symbols (annotations) instead; sliding doors, shutters and garage doors draw as they are
    items = [i for i in ctx.scene.items if not annotate.swings(i)]
    if not items:
        return
    _cut_faces(ctx)
    _edge_lines(ctx, items)
    _cut_lines(ctx)
    annotate.for_plan(ctx)  # chains, building labels, door swings, the model's own dimensions


def _plan_title(ctx) -> str:
    above = _cut_above(ctx.spec)
    return "GROUND FLOOR PLAN" if abs(above - CUT_ABOVE) < 1e-9 else f"PLAN AT {above:+.2f}"


# ---- section --------------------------------------------------------------------------------------------------------

def _section_plane(prj, spec, sc):
    """(origin (3,), normal (3,) level unit): the Section tool's plane when it is usable, else side and offset."""
    o = spec.options
    if "origin" in o and "normal" in o:
        try:
            origin = np.asarray(o["origin"], float).reshape(-1)
            n = np.asarray(o["normal"], float).reshape(-1)
        except (TypeError, ValueError):
            origin = n = np.zeros(0)
        if len(origin) >= 3 and len(n) >= 2 and np.isfinite(origin[:3]).all() and np.isfinite(n[:2]).all():
            h = math.hypot(n[0], n[1])
            if h > 1e-6:
                return origin[:3].copy(), np.array([n[0] / h, n[1] / h, 0.0])
    look = _facing(prj, _side(spec, "N"))
    off = _num(o.get("offset", 0.0), 0.0)
    mid = _middle(sc)
    origin = np.array([mid[0] + look[0] * off, mid[1] + look[1] * off, sc.lowest_base])
    return origin, np.array([look[0], look[1], 0.0])


def _section_setup(prj, spec, sc):
    origin, normal = _section_plane(prj, spec, sc)
    mid = _middle(sc)
    m = np.array([mid[0], mid[1], sc.lowest_base])
    anchor = m - normal * float(np.dot(m - origin, normal))  # the design's middle moved onto the plane
    proj = linework.Projection.side(anchor, normal[:2], spec.scale)
    return proj, (tuple(map(float, origin)), tuple(map(float, normal)))


def _section_build(ctx) -> None:
    items = ctx.scene.items
    kept = linework.clip_triangles(_all_tris(items), ctx.clip[0], ctx.clip[1]) if items else np.zeros((0, 3, 3))
    if len(_finite(kept)) == 0:
        return  # nothing on the side the section looks at: "Nothing to draw in this view.", not a lone ground line
    _cut_faces(ctx)
    _edge_lines(ctx, items)
    _cut_lines(ctx)
    _ground_line(ctx, ctx.clip[0], ctx.clip[1], kept)
    annotate.for_side(ctx)  # level marks, the model's own dimensions


# ---- elevation ------------------------------------------------------------------------------------------------------

def _elevation_setup(prj, spec, sc):
    look = -_facing(prj, _side(spec, "S"))  # the "N" elevation is seen from the north, looking south
    mid = _middle(sc)
    return linework.Projection.side((mid[0], mid[1], sc.lowest_base), look, spec.scale), None


def _elevation_build(ctx) -> None:
    items = ctx.scene.items
    if not items:
        return
    _edge_lines(ctx, items)
    _ground_line(ctx, ctx.proj.anchor, ctx.proj.look, _all_tris(items))
    annotate.for_side(ctx)  # level marks, the model's own dimensions


def _elevation_title(ctx) -> str:
    return f"{SIDE_NAMES[_side(ctx.spec, 'S')]} ELEVATION"


# ---- site plan ------------------------------------------------------------------------------------------------------

def _site_setup(prj, spec, sc):
    mid = _middle(sc, with_ground=True)
    return details.turned(linework.Projection.plan(mid, spec.scale), details.turn(spec)), None


def _site_extent(prj, spec):
    """(width, height) m a site plan covers: the items, the ground and what its contributors say they draw."""
    from . import scene as _scene

    sc = _scene.gather(prj, spec.items)
    boxes = kinds.contributor_boxes(prj, spec)
    b = _bounds([i.tris for i in sc.items] + [g.tris for g in sc.ground])
    if b is not None:
        boxes.append((b[0][0], b[0][1], b[1][0], b[1][1]))
    if not boxes:
        return None
    a = np.asarray(boxes, float)
    return float(a[:, 2].max() - a[:, 0].min()), float(a[:, 3].max() - a[:, 1].min())


def _terrain_outline(sc) -> np.ndarray:
    """(M, 2, 3) boundary edges of the terrain."""
    es = EdgeSet.concat([g.edges for g in sc.ground])
    if len(es) == 0:
        return np.zeros((0, 2, 3))
    return np.stack([es.a[es.hard], es.b[es.hard]], axis=1)


def _site_build(ctx) -> None:
    edge = _terrain_outline(ctx.scene)
    if not ctx.scene.items and not len(edge):
        return
    _edge_lines(ctx, ctx.scene.items, extra_detail=edge)
    annotate.for_site(ctx)  # building labels without sizes


# ---- registration ---------------------------------------------------------------------------------------------------

PLAN = kinds.ViewKind("plan", "Plan", _plan_setup, _plan_build, _plan_title)
SECTION = kinds.ViewKind("section", "Section", _section_setup, _section_build,
                         lambda ctx: "SECTION A-A")  # a sheet letters its sections A, B, C... (layout.compose)
ELEVATION = kinds.ViewKind("elevation", "Elevation", _elevation_setup, _elevation_build, _elevation_title)
SITE = kinds.ViewKind("site", "Site plan", _site_setup, _site_build, lambda ctx: "SITE PLAN", extent=_site_extent)

_UNREGISTER = [kinds.register_view_kind(k) for k in (PLAN, SECTION, ELEVATION, SITE)]
