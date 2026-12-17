"""What is in the model, counted and measured (no Qt; ui/measure_make_dialogs.py shows it): floor, wall and roof area,
surface and volume of buildings and models, the table behind Generate Report, and the area of one picked face.

How things are measured
- Floor area: the building's outline on the ground, holes (courtyards) taken off.
- Wall area: upright faces in the walls' look, with the holes that components cut in them (windows, doors) taken off.
- Roof area: faces open to the sky, along the slope. Where a roof piece sits on the walls only the roof counts, not
  the top of the walls under it; its eaves count, its thin edge and underside don't.
- Surface: every outside face. Volume: only for closed shapes, else None (shown blank).
- A model (not a building) has a surface and a volume, no floor, wall or roof area.
Lengths are in metres. Nothing here changes the project.
"""
from __future__ import annotations

import csv
import io
import math
import re
from dataclasses import dataclass, field

import numpy as np
import shapely

from . import csg, lines3d, units
from .openings import cut_openings
from .outlines import FLOOR, ROOF, WALL, extrude_buildings
from .roofs import whole
from .solid import Solid

UPRIGHT = 0.7  # a wall face leans at most this much (z of its normal); more and it is an underside
GROUPINGS = (("name", "Component or name"), ("tag", "Tag"), ("material", "Material"), ("kind", "Kind"),
             ("storey", "Storey"))
PRICE_PER = (("count", "each"), ("floor", "floor area"), ("wall", "wall area"), ("roof", "roof area"),
             ("surface", "surface"), ("volume", "volume"))
NUMBERS = ("floor", "wall", "roof", "surface")


# ---------------------------------------------------------------------------------------------- measuring one thing
@dataclass
class Measured:
    """One building or model. floor, wall and roof are None for a model; volume is None when it isn't closed."""

    kind: str  # "building" | "model"
    id: int
    name: str
    floor: float | None
    wall: float | None
    roof: float | None
    surface: float
    volume: float | None
    closed: bool
    size: tuple  # (length, width, height): its own size, however it is turned
    materials: dict = field(default_factory=dict)  # label -> {"floor", "wall", "roof", "surface"}


def triangle_areas(V, F) -> np.ndarray:
    V, F = np.asarray(V, float).reshape(-1, 3), np.asarray(F, np.int64).reshape(-1, 3)
    if not len(F):
        return np.zeros(0)
    t = V[F]
    return np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2.0


def _triangle_normals(V, F) -> np.ndarray:
    t = np.asarray(V, float)[np.asarray(F, np.int64)]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    length = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.where(length > 0, length, 1.0)


def mesh_closed(V, F) -> bool:
    """No gap anywhere: each edge is used as often one way round as the other (corners within 1e-6 m are one)."""
    from .solid_ops import _welded

    V, F = _welded(V, F)
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    if not len(F):
        return False
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    way = np.where(e[:, 0] < e[:, 1], 1, -1)
    _u, inv = np.unique(np.sort(e, axis=1), axis=0, return_inverse=True)
    return not np.any(np.bincount(inv.reshape(-1), weights=way))


def _shells(b) -> list:
    """The closed shells a building is made of: its walls, and its roof piece."""
    out = [b.solid if b.solid is not None else Solid.from_prism(b.polygon, b.base_z, b.roof_z)]
    if getattr(b, "roof", None) is not None:
        out.append(b.roof.solid)
    return out


def building_volume(b) -> float | None:
    """Inside volume of the walls and the roof piece together (what they share counts once); None: not closed."""
    shells = _shells(b)
    meshes = []
    for s in shells:
        V, F, _faces = s.triangles()
        if not len(F) or not (s.is_closed() or mesh_closed(V, F)):
            return None
        meshes.append((V, np.asarray(F, np.int64), None, np.zeros(len(F), np.int64)))
    total = sum(abs(s.volume()) for s in shells)
    if len(shells) == 2 and shells[1].vertices[:, 2].min() < shells[0].vertices[:, 2].max() - 1e-3:
        try:  # a roof let down into the walls (it was moved): the shared part once
            V, F, _uv, _tag = csg.csg("intersect", meshes[0], meshes[1])
            total -= abs(csg.mesh_volume(V, F)) if len(F) else 0.0
        except Exception:  # noqa: BLE001 - a shape the engine can't cut: both volumes added
            pass
    return float(total)


def label_of_texture(tex) -> str:
    return str(getattr(tex, "name", "") or "").strip() or "Picture"


def colour_label(rgb) -> str:
    r, g, b = (int(round(float(c))) for c in tuple(rgb)[:3])
    return f"Colour #{r:02X}{g:02X}{b:02X}"


def _covered_share(b, V, F, sel) -> np.ndarray:
    """For the walls' upward triangles *sel*: the share of each that lies under the building's roof piece."""
    out = np.zeros(len(sel))
    if getattr(b, "roof", None) is None or not len(sel):
        return out
    rs = b.roof.solid
    nz = rs.normals()[:, 2]
    seat = [shapely.Polygon(rs.vertices[face[0], :2], [rs.vertices[h, :2] for h in face[1:]]).buffer(0)
            for f, face in enumerate(rs.faces) if abs(nz[f]) > 0.01]
    if not seat:
        return out
    over = shapely.union_all(seat)
    tri = shapely.polygons(V[F[sel]][:, :, :2])
    plan = shapely.area(tri)
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.where(plan > 1e-12, shapely.area(shapely.intersection(tri, over)) / plan, 1.0)
    return np.clip(share, 0.0, 1.0)


def _sills(b) -> set:
    """Face keys of the walls' upward faces with something over them (the sill of a window pushed in): no roof."""
    s = b.solid
    if s is None:
        return set()
    normals = s.normals()
    down = s._overhangs(normals, float(s.vertices[:, 2].min()))
    if not down:
        return set()
    return {f"solid:{f}" for f in np.flatnonzero(normals[:, 2] > 0.3) if s._under_cover(int(f), down)}


def measure_building(prj, b, openings=None) -> Measured:
    openings = prj.component_openings() if openings is None else openings
    mesh = extrude_buildings([b])
    if openings:
        mesh = cut_openings(mesh, openings)
    V, F = np.asarray(mesh.vertices, float), np.asarray(mesh.faces, np.int64)
    area = triangle_areas(V, F)
    nz = _triangle_normals(V, F)[:, 2] if len(F) else np.zeros(0)
    kinds, parts, keys = np.asarray(mesh.kinds), np.asarray(mesh.parts), mesh.face_keys
    roof = np.where((kinds == ROOF) & (nz > 0.01), area, 0.0)
    sel = np.flatnonzero((parts == 0) & (roof > 0))
    roof[sel] *= 1.0 - _covered_share(b, V, F, sel)
    sills = _sills(b)
    if sills:
        roof[np.array([k in sills for k in keys], bool)] = 0.0
    wall = np.where((kinds == WALL) & (np.abs(nz) <= UPRIGHT), area, 0.0)
    floor = np.where(kinds == FLOOR, area, 0.0)
    mats: dict = {}
    for key in dict.fromkeys(zip(kinds.tolist(), keys.tolist())):  # each face's own paint
        on = (kinds == key[0]) & (keys == key[1])
        w, r, f = float(wall[on].sum()), float(roof[on].sum()), float(floor[on].sum())
        if w + r + f <= 1e-9:
            continue
        tex = prj.face_texture_at(b.id, face_key=key[1]) if key[1] else None
        label = label_of_texture(tex) if tex is not None else colour_label(prj.colors[key[0]])
        e = mats.setdefault(label, dict.fromkeys(NUMBERS, 0.0))
        e["wall"] += w
        e["roof"] += r
        e["floor"] += f
        e["surface"] += w + r + f
    wv, wf, _faces = whole(b).triangles()
    volume = building_volume(b)
    return Measured("building", int(b.id), (b.name or "").strip() or "Building", float(b.polygon.area),
                    float(wall.sum()), float(roof.sum()), float(triangle_areas(wv, wf).sum()), volume,
                    volume is not None, building_size(b), mats)


def building_size(b) -> tuple:
    """(length, width, height) of the building with its roof, along its own walls."""
    P = np.vstack([s.vertices for s in _shells(b)])
    l, w = plan_size(P[:, :2], b.polygon)
    return l, w, float(P[:, 2].max() - P[:, 2].min())


def plan_size(xy, outline) -> tuple:
    """(longer, shorter) side of the rectangle round points *xy* that is turned like *outline*'s tightest one."""
    rect = shapely.minimum_rotated_rectangle(outline)
    if rect.geom_type != "Polygon":
        d = np.ptp(np.asarray(xy, float), axis=0)
        return float(max(d)), float(min(d))
    c = np.asarray(rect.exterior.coords)
    u = c[1] - c[0]
    u = u / max(float(np.linalg.norm(u)), 1e-12)
    xy = np.asarray(xy, float)
    d = float(np.ptp(xy @ u)), float(np.ptp(xy @ np.array([-u[1], u[0]])))
    return max(d), min(d)


def model_size(m) -> tuple:
    """(length, width, height) of a model in its own axes, scaled as it is now: the same for a copy that was turned."""
    P = [np.asarray(p.vertices, float).reshape(-1, 3) for p in m.parts if len(p.vertices)]
    if not P:
        return 0.0, 0.0, 0.0
    P = np.vstack(P)
    scale = np.linalg.norm(np.asarray(m.matrix, float)[:3, :3], axis=0)
    return _long_first(np.ptp(P, axis=0) * scale)


def _long_first(d) -> tuple:
    return float(max(d[0], d[1])), float(min(d[0], d[1])), float(d[2])


def measure_model(prj, m) -> Measured:
    mats: dict = {}
    surface = 0.0
    for part, world in zip(m.parts, m.world_parts()):
        a = float(triangle_areas(world[1], world[2]).sum())
        surface += a
        if m.color is not None:
            label = colour_label(m.color)
        elif part.image is not None:
            label = (part.name or "").strip() or "Picture"
        else:
            label = colour_label(part.color if part.color is not None else (200, 200, 200))
        e = mats.setdefault(label, dict.fromkeys(NUMBERS, 0.0))
        e["surface"] += a
    V, F = m.world_mesh()
    F = np.asarray(F, np.int64).reshape(-1, 3)
    closed = mesh_closed(V, F)
    volume = abs(float(csg.mesh_volume(np.asarray(V, float), F))) if closed else None
    return Measured("model", int(m.id), (m.name or "").strip() or "Model", None, None, None, surface, volume,
                    closed, model_size(m), mats)


def measure_items(prj, bids, mids) -> list:
    """Measured of each of these buildings and models, in the project's order."""
    bids, mids = {int(i) for i in bids}, {int(i) for i in mids}
    openings = prj.component_openings() if bids else []
    return ([measure_building(prj, b, openings) for b in prj.buildings if b.id in bids]
            + [measure_model(prj, m) for m in prj.models if m.id in mids and not lines3d.is_lines(m)])


def add_up(items) -> dict:
    """Totals of *items*: floor / wall / roof (None when there is no building), surface, volume (None when one of
    them isn't closed), closed, count, open (the names of those that aren't closed)."""
    out = {"count": len(items)}
    for k in NUMBERS:
        vals = [getattr(i, k) for i in items if getattr(i, k) is not None]
        out[k] = float(sum(vals)) if vals else None
    out["open"] = [i.name for i in items if not i.closed]
    out["closed"] = bool(items) and not out["open"]
    out["volume"] = float(sum(i.volume for i in items)) if out["closed"] else None
    return out


def face_area(prj, kind: str, iid: int, point, normal) -> float | None:
    """Area of the one flat face of a building or model at *point*; None when there is no face there."""
    if kind == "building":
        b = prj.building(int(iid))
        if b is None:
            return None
        s = whole(b)
        f = s.face_at(point, normal)
        return None if f is None else s.area(f)
    m = prj.model(int(iid))
    if m is None:
        return None
    V, F = m.world_mesh()
    return flat_patch_area(V, F, point, normal)


def flat_patch_area(V, F, point, normal=None, tol: float = 0.02) -> float | None:
    """Area of the triangles joined edge to edge in the plane of the triangle nearest to *point*."""
    from .dimensions import _point_triangle_distance
    from .solid_ops import _welded

    V, F = _welded(V, F)
    if not len(F):
        return None
    p = np.asarray(point, float)
    N, area = _triangle_normals(V, F), triangle_areas(V, F)
    d = _point_triangle_distance(p, V[F[:, 0]], V[F[:, 1]], V[F[:, 2]])
    d[area < 1e-12] = np.inf
    near = d <= d.min() + 1e-6
    if normal is not None and np.any(near):
        facing = np.abs(N @ (np.asarray(normal, float) / max(float(np.linalg.norm(normal)), 1e-12)))
        start = int(np.argmax(np.where(near, facing, -1.0)))
    else:
        start = int(np.argmin(d))
    if not d[start] <= tol:
        return None
    reach = float(np.ptp(V, axis=0).max())
    n, o = N[start], V[F[start, 0]]
    off = np.abs((V - o) @ n) <= max(1e-5, 1e-6 * reach)
    flat = np.flatnonzero(off[F].all(axis=1) & (np.abs(N @ n) > 0.999) & (area > 1e-12))
    E = np.sort(np.vstack([F[flat][:, [0, 1]], F[flat][:, [1, 2]], F[flat][:, [2, 0]]]), axis=1)
    owner = np.tile(flat, 3)
    by_edge: dict = {}
    for e, f in zip(map(tuple, E.tolist()), owner.tolist()):
        by_edge.setdefault(e, []).append(f)
    seen, todo = {start}, [start]
    while todo:
        tri = F[todo.pop()].tolist()
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            for g in by_edge.get((min(a, b), max(a, b)), ()):
                if g not in seen:
                    seen.add(g)
                    todo.append(g)
    return float(area[sorted(seen)].sum())


# ---------------------------------------------------------------------------------------------- the report
@dataclass
class Row:
    name: str
    count: int = 0
    floor: float | None = None
    wall: float | None = None
    roof: float | None = None
    surface: float | None = None
    volume: float | None = None  # None: at least one of them isn't closed
    size: tuple | None = None  # None: they differ
    price: float | None = None
    buildings: set = field(default_factory=set)
    models: set = field(default_factory=set)


@dataclass
class _Thing:
    """What one count in the report stands for: a building, a model, or a whole copy of a component."""

    name: str
    items: list
    size: tuple
    price: float | None = None


def shown_items(prj) -> tuple:
    """(building ids, model ids) that aren't hidden by a tag or a storey."""
    hb, hm = prj.hidden_items()
    return {b.id for b in prj.buildings} - hb, {m.id for m in prj.models} - hm


def _component_of(prj, kind: str, iid: int):
    """The outermost component copy holding the thing, or None."""
    for gid in prj.item_chain(kind, int(iid)):
        g = prj.group(gid)
        if g is not None and g.is_component:
            return g
    return None


def _component_size(prj, g, items) -> tuple:
    """Size of a component copy along its own axes, scaled as it is now."""
    M = np.asarray(g.matrix, float)[:3, :3]
    axes = M / np.maximum(np.linalg.norm(M, axis=0), 1e-12)
    P = []
    for i in items:
        if i.kind == "building":
            P += [s.vertices for s in _shells(prj.building(i.id))]
        else:
            P.append(np.asarray(prj.model(i.id).world_mesh()[0], float))
    P = [p for p in P if len(p)]
    if not P:
        return 0.0, 0.0, 0.0
    try:
        d = np.ptp(np.vstack(P) @ np.linalg.inv(axes).T, axis=0)
    except np.linalg.LinAlgError:
        d = np.ptp(np.vstack(P), axis=0)
    return _long_first(d)


def parse_price(text) -> float | None:
    """The number in a price such as "RM 1,250.50" or "12"; None when there is none."""
    t = "".join(ch for ch in str(text or "") if ch.isdigit() or ch == ".").strip(".")
    try:
        v = float(t)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def base_name(name: str) -> str:
    """The name without what the app adds to a copy's ("Chair copy 2" and "Chair (3)" are Chairs)."""
    out = re.sub(r"(?: copy(?: \d+)?| \(\d+\))+$", "", str(name or "").strip())
    return out or str(name)


def kind_label(prj, kind: str, iid: int) -> str:
    if kind == "building":
        return "Building"
    source = str(getattr(prj.model(iid), "source", "") or "")
    if source.startswith("design:"):
        return "Design"
    return "Imported model" if "." in source else "Model"


def storey_label(prj, kind: str, iid: int) -> str:
    from .storeys import building_on_storey, sorted_storeys

    levels = sorted_storeys(list(getattr(prj, "storeys", None) or []))
    if kind == "building":
        b = prj.building(iid)
        for s in levels:
            if building_on_storey(b, s):
                return s.name
        z = float(b.base_z)
    else:
        z = float(prj.model(iid).bounds()[0][2])
    for s in levels:
        if s.elevation - 0.05 <= z < s.top_elevation - 0.05:
            return s.name
    return "No storey"


def _add(a, b):
    return b if a is None else a if b is None else a + b


def build_report(prj, by: str = "name", bids=None, mids=None) -> list:
    """Rows for the buildings and models given (None: everything shown), grouped *by* one of GROUPINGS, by name.

    By component or name, a copy of a component counts once with all that is in it; by anything else each building and
    model counts. By material, each area is under the material that is on it, and a volume only under a material that
    covers the whole thing."""
    if by not in dict(GROUPINGS):
        raise ValueError(f"The report can't be grouped by {by!r}.")
    if bids is None and mids is None:
        bids, mids = shown_items(prj)
    items = measure_items(prj, bids or (), mids or ())
    rows: dict[str, Row] = {}
    whole_volume: dict[str, bool] = {}
    sizes: dict[str, list] = {}

    def put(label, things, numbers, volume, size, price=None):
        r = rows.setdefault(label, Row(label))
        r.count += 1
        for k in NUMBERS:
            setattr(r, k, _add(getattr(r, k), numbers.get(k)))
        whole_volume[label] = whole_volume.get(label, True) and volume is not None
        r.volume = _add(r.volume, volume)
        sizes.setdefault(label, []).append(size)
        r.price = price if r.price is None else r.price
        for i in things:
            (r.buildings if i.kind == "building" else r.models).add(i.id)

    if by == "name":
        inside: dict[int, list] = {}
        loose = []
        same_shape: dict[tuple, str] = {}  # copies of a model share its parts: they are one line, whatever their names
        for i in items:
            g = _component_of(prj, i.kind, i.id)
            if g is None:
                name = base_name(i.name)
                if i.kind == "model":
                    name = same_shape.setdefault(tuple(id(p) for p in prj.model(i.id).parts), name)
                loose.append(_Thing(name, [i], i.size))
            else:
                inside.setdefault(g.id, []).append(i)
        first = {}  # "Shelf 2", as the app numbers a second Shelf, is a Shelf when it is as big as the Shelf
        for t in loose:
            first.setdefault(t.name, t.size)
        for t in loose:
            bare = re.sub(r" \d+$", "", t.name)
            if t.items[0].kind == "model" and bare in first and np.allclose(first[bare], t.size, atol=1e-3):
                t.name = bare
        for gid, its in inside.items():
            g = prj.group(gid)
            d = prj.definition(g.definition)
            price = parse_price((d.attributes or {}).get("price")) if d is not None else None
            loose.append(_Thing(g.definition, its, _component_size(prj, g, its), price))
        for t in loose:
            put(t.name, t.items, add_up(t.items), add_up(t.items)["volume"], t.size, t.price)
    elif by == "material":
        for i in items:
            for label, numbers in i.materials.items():
                n = {k: (None if getattr(i, k) is None and not numbers[k] else numbers[k]) for k in NUMBERS}
                put(label, [i], n, i.volume if len(i.materials) == 1 else None, i.size)
    else:
        for i in items:
            if by == "tag":
                thing = prj.building(i.id) if i.kind == "building" else prj.model(i.id)
                label = "Untagged" if str(thing.layer) == "0" else str(thing.layer)
            else:
                label = (kind_label if by == "kind" else storey_label)(prj, i.kind, i.id)
            put(label, [i], {k: getattr(i, k) for k in NUMBERS}, i.volume, i.size)
    for label, r in rows.items():
        if not whole_volume[label]:
            r.volume = None
        S = np.array(sizes[label], float)
        r.size = tuple(S[0].tolist()) if np.all(np.abs(S - S[0]) < 1e-3) else None
    order = {}
    if by == "storey":
        from .storeys import sorted_storeys

        order = {s.name: k for k, s in enumerate(sorted_storeys(list(prj.storeys)))}
    return sorted(rows.values(), key=lambda r: (order.get(r.name, len(order)), r.name.lower(), r.name))


def quantity(row: Row, per: str) -> float | None:
    """How much of *row* a price *per* ("count", "floor", ... "volume", in m² or m³) is for."""
    if per not in dict(PRICE_PER):
        raise ValueError(f"A price can't be per {per!r}.")
    return float(row.count) if per == "count" else getattr(row, per)


def unit_factors(unit: str) -> tuple:
    """((area factor, its name), (volume factor, its name)) for the table: m² and m³, or ft² and ft³."""
    if units.normalize_unit(unit) in ("ft", "ft_in"):
        return (units.SQFT_PER_SQM, "sq ft"), (1.0 / units.FOOT_M ** 3, "cu ft")
    return (1.0, "m²"), (1.0, "m³")


def cost(row: Row, per: str = "count", unit: str = "m") -> float | None:
    """The row's price times its quantity (in the units shown); None without a price or a quantity."""
    q = quantity(row, per)
    if row.price is None or q is None:
        return None
    (fa, _), (fv, _) = unit_factors(unit)
    return float(row.price) * q * (1.0 if per == "count" else fv if per == "volume" else fa)


def size_text(size, unit: str = "m") -> str:
    if size is None:
        return "different sizes"
    return " × ".join(units.format_length(v, unit) for v in size)


def report_table(rows, per: str = "count", unit: str = "m", currency: str = "RM") -> tuple:
    """(headings, rows of cells, the totals row); a cell is text, a number, or None (blank)."""
    (fa, na), (fv, nv) = unit_factors(unit)
    per_name = {"count": "each", "volume": f"per {nv}"}.get(per, f"per {na} of {dict(PRICE_PER)[per]}")
    head = ["Name", "Count", f"Floor area ({na})", f"Wall area ({na})", f"Roof area ({na})", f"Surface ({na})",
            f"Volume ({nv})", "Size (L × W × H)", f"Price {per_name} ({currency})", f"Cost ({currency})"]

    def scaled(v, f):
        return None if v is None else v * f

    body = [[r.name, r.count, *(scaled(getattr(r, k), fa) for k in NUMBERS), scaled(r.volume, fv),
             size_text(r.size, unit), r.price, cost(r, per, unit)] for r in rows]
    total = ["Total", sum(r.count for r in rows)]
    for c in range(2, 7):
        vals = [line[c] for line in body if line[c] is not None]
        total.append(sum(vals) if vals else None)
    costs = [line[9] for line in body if line[9] is not None]
    return head, body, total + ["", None, sum(costs) if costs else None]


# ---------------------------------------------------------------------------------------------- CSV and the clipboard
def safe_cell(v) -> str:
    """A cell for a spreadsheet: text that would start a formula (= + - @, a tab or a new line) gets a ' before it;
    numbers are plain, without thousands commas."""
    if v is None:
        return ""
    if isinstance(v, (bool, int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return f"{float(v):.3f}" if math.isfinite(float(v)) else ""
    text = str(v)
    return "'" + text if text.lstrip(" ")[:1] in ("=", "+", "-", "@", "\t", "\r", "\n", "＝", "＋", "－", "＠") \
        and text else text


def table_csv(lines) -> bytes:
    """The table as a CSV file's bytes that Excel opens right: UTF-8 with its mark, safe cells."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\r\n")
    for line in lines:
        w.writerow([safe_cell(v) for v in line])
    return b"\xef\xbb\xbf" + buf.getvalue().encode("utf-8")


def table_text(lines) -> str:
    """The table for pasting into a spreadsheet: cells between tabs."""
    return "\n".join("\t".join(" ".join(safe_cell(v).split()) if isinstance(v, str) else safe_cell(v) for v in line)
                     for line in lines)
