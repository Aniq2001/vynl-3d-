"""Cut list and cutting plan (no Qt; ui/measure_make_dialogs.py shows them): the boards and panels in a design with
their sizes, equal ones counted together, and how to lay them on sheets or lengths of stock.

Sizes are the tightest box round each part, however it is turned. The plan works in whole hundredths of a millimetre,
so "never over each other, never off the sheet" is exact. Every cut runs right across the piece being cut
(a table or panel saw can make it), and the saw's kerf is kept between neighbours.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

SAME_MM = 0.5  # parts whose three sizes are this close are the same part
BOX_SHARE = 0.9  # a part that fills less of its box than this isn't a plain board
MAX_PARTS = 5000  # pieces a plan is made for
MAX_PIECES = 3000  # separate pieces looked for in one model
UNIT = 100  # a millimetre is this many steps in the plan


# ---------------------------------------------------------------------------------------------- one part's box
def box_size(V, F=None) -> tuple:
    """(length, width, thickness), longest first, of the tightest box round the points *V* that lies along one of the
    faces *F* (or along the axes)."""
    import shapely

    V = np.asarray(V, float).reshape(-1, 3)
    if not len(V):
        return 0.0, 0.0, 0.0
    V = V - V.mean(axis=0)
    ways = [np.eye(3)[2], np.eye(3)[0], np.eye(3)[1]]
    if F is not None and len(F):
        t = V[np.asarray(F, np.int64).reshape(-1, 3)]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        a = np.linalg.norm(n, axis=1)
        n, a = n[a > 1e-14] / a[a > 1e-14][:, None], a[a > 1e-14]
        n = np.where((n[:, [2]] < -1e-9) | ((np.abs(n[:, [2]]) <= 1e-9) & ((n[:, [0]] < -1e-9) | (
            (np.abs(n[:, [0]]) <= 1e-9) & (n[:, [1]] < 0)))), -n, n)  # both sides of a board count as one way
        if len(n):
            _keys, inv = np.unique(np.round(n, 3), axis=0, return_inverse=True)
            inv = inv.reshape(-1)
            size = np.bincount(inv, weights=a)
            mean = np.column_stack([np.bincount(inv, weights=a * n[:, k]) for k in range(3)])
            ways = [mean[k] / np.linalg.norm(mean[k]) for k in np.argsort(-size, kind="stable")[:12]] + ways
    best = None
    for w in ways:
        u = np.cross(w, (1.0, 0.0, 0.0) if abs(w[0]) < 0.9 else (0.0, 1.0, 0.0))
        u /= np.linalg.norm(u)
        v = np.cross(w, u)
        flat = np.column_stack([V @ u, V @ v])
        rect = shapely.minimum_rotated_rectangle(shapely.multipoints(flat))
        if rect.geom_type == "Polygon":
            c = np.asarray(rect.exterior.coords)
            d = float(np.linalg.norm(c[1] - c[0])), float(np.linalg.norm(c[2] - c[1]))
        else:  # all on one line from here
            d = float(getattr(rect, "length", 0.0)), 0.0
        dims = (*d, float(np.ptp(V @ w)))
        vol = dims[0] * dims[1] * dims[2]
        if best is None or vol < best[0] * (1 - 1e-9) - 1e-18:
            best = (vol, dims)
    return tuple(sorted(best[1], reverse=True))


# ---------------------------------------------------------------------------------------------- the parts of a design
@dataclass
class Part:
    """Equal pieces: sizes in mm (length the longest), how many, of what material."""

    name: str
    length: float
    width: float
    thickness: float
    material: str
    count: int = 1
    plain: bool = True  # False: not a plain box; the size is the box it is cut from
    things: list = field(default_factory=list)  # [("building" | "model", id)], once for each piece

    @property
    def area_m2(self) -> float:
        return self.length * self.width * 1e-6 * self.count


def _pieces(V, F) -> list:
    """Index arrays of the triangles of each separate piece (joined through shared corners)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    from .solid_ops import _welded

    V, F = _welded(V, F)
    if not len(F):
        return []
    i = np.concatenate([F[:, 0], F[:, 1]])
    j = np.concatenate([F[:, 1], F[:, 2]])
    n, lab = connected_components(coo_matrix((np.ones(len(i)), (i, j)), shape=(len(V), len(V))), directed=False)
    of = lab[F[:, 0]]
    order = np.argsort(of, kind="stable")
    cuts = np.flatnonzero(np.diff(of[order])) + 1
    return np.split(order, cuts)


def parts_of(prj, bids, mids, split: bool = True) -> list:
    """The Part rows of these buildings and models, biggest first. *split*: each separate piece of a model (a frame
    made of members) is a part; else the model is one part. The sizes are the real ones, scaled as they are now."""
    from . import csg, lines3d
    from .model_report import base_name, colour_label, mesh_closed
    from .roofs import whole

    found = []  # (name, size in mm, material, plain, thing)

    def put(name, V, F, material, thing):
        size = tuple(1000.0 * s for s in box_size(V, F))
        if size[0] < 0.1:  # a speck
            return
        box = size[0] * size[1] * size[2] * 1e-9
        plain = True
        if box > 0 and mesh_closed(V, F):
            plain = abs(csg.mesh_volume(V, F)) / box >= BOX_SHARE
        found.append((name, size, material, plain, thing))

    bids, mids = {int(i) for i in bids}, {int(i) for i in mids}
    for b in prj.buildings:
        if b.id in bids:
            V, F, _faces = whole(b).triangles()
            tex = prj.face_texture_at(b.id, face_key="wall:0:0" if b.solid is None else "solid:0")
            from .model_report import label_of_texture
            from .outlines import WALL

            put((b.name or "").strip() or "Building", V, np.asarray(F, np.int64),
                label_of_texture(tex) if tex is not None else colour_label(prj.colors[WALL]), ("building", b.id))
    for m in prj.models:
        if m.id not in mids or lines3d.is_lines(m):  # free lines are no board
            continue
        Vs, Fs, owner, k = [], [], [], 0
        for i, world in enumerate(m.world_parts()):
            v, f = np.asarray(world[1], float).reshape(-1, 3), np.asarray(world[2], np.int64).reshape(-1, 3)
            Vs.append(v)
            Fs.append(f + k)
            owner.append(np.full(len(f), i))
            k += len(v)
        if not Vs or not sum(len(f) for f in Fs):
            continue
        V, F, owner = np.vstack(Vs), np.vstack(Fs), np.concatenate(owner)
        groups = _pieces(V, F) if split else [np.arange(len(F))]
        if len(groups) > MAX_PIECES:
            raise ValueError(f"'{m.name}' is made of {len(groups):,} separate pieces: too many for a cut list. "
                             "Untick \"Separate pieces\" to count it as one part.")
        for sel in groups:
            part = m.parts[int(np.bincount(owner[sel]).argmax())]
            if m.color is not None:
                material = colour_label(m.color)
            elif part.image is not None:
                material = (part.name or "").strip() or "Picture"
            else:
                material = colour_label(part.color if part.color is not None else (200, 200, 200))
            put(base_name(m.name), V[F[sel]].reshape(-1, 3), np.arange(3 * len(sel)).reshape(-1, 3), material,
                ("model", m.id))
    return _grouped(found)


def _grouped(found) -> list:
    out: list[Part] = []
    by: dict[tuple, list] = {}
    names: dict[int, list] = {}
    for name, size, material, plain, thing in sorted(found, key=lambda r: tuple(-s for s in r[1])):
        row = next((p for p in by.get((material, plain), ())
                    if max(abs(a - b) for a, b in zip(size, (p.length, p.width, p.thickness))) <= SAME_MM), None)
        if row is None:
            row = Part(name, *(round(s, 1) for s in size), material, 0, plain)
            by.setdefault((material, plain), []).append(row)
            out.append(row)
        row.count += 1
        row.things.append(thing)
        names.setdefault(id(row), []).append(name)
    for row in out:  # the app numbers copies ("Stud 2", "Stud 3"): equal parts are all Studs here
        every = list(dict.fromkeys(re.sub(r" \d+$", "", n) or n for n in names[id(row)]))
        row.name = ", ".join(every[:3]) + (" and more" if len(every) > 3 else "")
    return sorted(out, key=lambda p: (p.material.lower(), -p.thickness, -p.length, -p.width))


# ---------------------------------------------------------------------------------------------- laying them out
@dataclass
class Placed:
    part: int  # index into the plan's parts
    x: float  # mm from the sheet's left edge, along its length
    y: float  # mm from its bottom edge
    length: float  # as it lies: along the sheet's length
    width: float
    turned: bool


@dataclass
class Sheet:
    length: float
    width: float
    material: str
    thickness: float
    placed: list = field(default_factory=list)

    @property
    def waste(self) -> float:
        """The share of the sheet that isn't parts (the saw's kerf counts as waste)."""
        return 1.0 - sum(p.length * p.width for p in self.placed) / (self.length * self.width)


@dataclass
class Plan:
    parts: list
    sheets: list
    too_big: list  # [(part index, how many)]: pieces that fit on no sheet
    kerf: float
    turn: bool

    @property
    def waste(self) -> float:
        total = sum(s.length * s.width for s in self.sheets)
        used = sum(p.length * p.width for s in self.sheets for p in s.placed)
        return 1.0 - used / total if total else 0.0


def _steps(mm) -> int:
    return int(round(float(mm) * UNIT))


def _pack(rects, W: int, H: int, K: int, turn: bool, split: str) -> list:
    """Guillotine packing of *rects* [(index, w, h)] in their order on W x H sheets (each already K bigger, as is
    each part, so K stays free between parts). Returns sheets of (index, x, y, w, h, turned). Each free piece is cut
    from the sheet by full cuts only, so parts can't meet."""
    sheets, free = [], []  # free[s]: [(x, y, w, h)]
    for i, w, h in rects:
        best = None
        ways = [(w, h, False)] + ([(h, w, True)] if turn and w != h else [])
        for s, holes in enumerate(free):
            for k, (_x, _y, fw, fh) in enumerate(holes):
                for a, b, t in ways:
                    if a <= fw and b <= fh:
                        score = (min(fw - a, fh - b), fw * fh - a * b, s, k, t)  # the snuggest place
                        if best is None or score < best[0]:
                            best = (score, s, k, a, b, t)
        if best is None:
            opts = [(min(W - a, H - b), t, a, b) for a, b, t in ways if a <= W and b <= H]
            _score, t, a, b = min(opts)
            sheets.append([])
            free.append([(0, 0, W, H)])
            best = (None, len(free) - 1, 0, a, b, t)
        _score, s, k, a, b, t = best
        x, y, fw, fh = free[s].pop(k)
        sheets[s].append((i, x, y, a, b, t))
        right, top = fw - a, fh - b
        if split == "long":
            across = right * fh >= top * fw  # keep the bigger offcut whole
        else:
            across = split == "x"
        pieces = [(x + a, y, right, fh), (x, y + b, a, top)] if across else \
            [(x + a, y, right, b), (x, y + b, fw, top)]
        free[s] += [p for p in pieces if p[2] > K and p[3] > K]
    return sheets


def _best_pack(rects, W, H, K, turn) -> list:
    """The best of a few packings: the fewest sheets, then the emptiest last one."""
    orders = [lambda r: (-r[1] * r[2], -max(r[1:]), r[0]), lambda r: (-max(r[1:]), -min(r[1:]), r[0]),
              lambda r: (-r[2], -r[1], r[0]), lambda r: (-r[1], -r[2], r[0])]
    best = None
    for order in (orders if len(rects) <= 800 else orders[:1]):
        todo = sorted(rects, key=order)
        for split in ("long", "x", "y") if len(rects) <= 800 else ("long",):
            got = _pack(todo, W, H, K, turn, split)
            fill = sorted(sum(p[3] * p[4] for p in s) for s in got)
            score = (len(got), fill[0] if fill else 0)
            if best is None or score < best[0]:
                best = (score, got)
    return best[1] if best else []


def cutting_plan(parts, sheet_length: float, sheet_width: float | None, kerf: float = 3.0, turn: bool = True) -> Plan:
    """Lay *parts* (Part rows) on sheets of *sheet_length* x *sheet_width* mm, each material and thickness on sheets
    of its own. *sheet_width* None: lengths of timber or steel as wide as the parts are (each width on its own
    stock, cut to length only). *kerf*: what the saw takes between two parts. *turn*: parts may lie across the sheet;
    else each keeps its length along the sheet's length (the grain). What fits nowhere is in Plan.too_big."""
    for v, what in ((sheet_length, "length"), (sheet_width, "width")):
        if v is not None and not (math.isfinite(float(v)) and float(v) > 0):
            raise ValueError(f"The sheet's {what} must be more than 0.")
    if not (math.isfinite(float(kerf)) and float(kerf) >= 0):
        raise ValueError("The saw cut can't be less than 0.")
    parts = list(parts)
    if sum(p.count for p in parts) > MAX_PARTS:
        raise ValueError(f"That is more than {MAX_PARTS:,} pieces: make the plan for fewer at a time.")
    K = _steps(kerf)
    stocks: dict[tuple, list] = {}
    too_big = []
    for i, p in enumerate(parts):
        if p.count <= 0:
            continue
        w, h = max(1, _steps(p.length)), max(1, _steps(p.width))
        W, H = _steps(sheet_length), h if sheet_width is None else _steps(sheet_width)
        fits = (w <= W and h <= H) or (turn and sheet_width is not None and h <= W and w <= H)
        if not fits:
            too_big.append((i, p.count))
            continue
        key = (p.material, round(p.thickness, 1), H)
        stocks.setdefault(key, []).extend([(i, w + K, h + K)] * p.count)
    sheets = []
    for (material, thickness, H), rects in stocks.items():
        W = _steps(sheet_length)
        for got in _best_pack(rects, W + K, H + K, K, turn and sheet_width is not None):
            s = Sheet(W / UNIT, H / UNIT, material, thickness)
            s.placed = [Placed(i, x / UNIT, y / UNIT, (a - K) / UNIT, (b - K) / UNIT, t) for i, x, y, a, b, t in got]
            sheets.append(s)
    return Plan(parts, sheets, too_big, K / UNIT, bool(turn))


# ---------------------------------------------------------------------------------------------- tables
def part_label(i: int) -> str:
    """A, B ... Z, AA, AB: the letter a part has in the list and on the drawings."""
    out = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        out = chr(65 + r) + out
    return out


def mm_text(v) -> str:
    return f"{float(v):.1f}".rstrip("0").rstrip(".")


def list_table(parts) -> list:
    """The cut list as lines of cells, headings first."""
    out = [["Part", "Name", "Count", "Length (mm)", "Width (mm)", "Thickness (mm)", "Material", "Note"]]
    for i, p in enumerate(parts):
        out.append([part_label(i), p.name, p.count, round(p.length, 1), round(p.width, 1), round(p.thickness, 1),
                    p.material, "" if p.plain else "not a plain box: size of the piece to cut it from"])
    return out


def plan_table(plan: Plan) -> list:
    """Where each piece lies, as lines of cells, headings first; then what didn't fit."""
    out = [["Sheet", "Sheet size (mm)", "Material", "Thickness (mm)", "Part", "From left (mm)", "From bottom (mm)",
            "Length (mm)", "Width (mm)", "Turned", "Waste (%)"]]
    for n, s in enumerate(plan.sheets, 1):
        for p in s.placed:
            out.append([n, f"{mm_text(s.length)} x {mm_text(s.width)}", s.material, s.thickness, part_label(p.part),
                        round(p.x, 2), round(p.y, 2), round(p.length, 2), round(p.width, 2),
                        "yes" if p.turned else "no", round(100 * s.waste, 1)])
    for i, n in plan.too_big:
        p = plan.parts[i]
        out.append(["too big", "", p.material, p.thickness, part_label(i), "", "", p.length, p.width, f"{n} pieces",
                    ""])
    return out
