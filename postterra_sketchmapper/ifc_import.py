"""Reads IFC files (.ifc, .ifczip; IFC2x3 and IFC4 as text), the files BIM programs share. Our own reader: no
ifcopenshell, no Qt.

Every element with a shape (wall, slab, roof, door, window, column, beam, stair, furniture ...) becomes a model of its
own with its name, its colours and its element type (``project.ifc_types``, so it goes out as the same thing again),
in a group for its storey. Things that use the same shape (the same window fifty times) share it.

Shapes it reads (ifc_shapes.py): extruded and revolved outlines with the usual steel and concrete profiles, round bars
along a path, breps with flat faces, tessellated face sets, shells, shapes used again (mapped items), boxes,
cylinders, cones and spheres, and cuts: openings in walls and slabs, and clipping by half spaces (a wall cut off under
a roof). Curved (NURBS) breps and the rarer sweeps are counted and left out; so are rooms, grids and notes.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .ifc_shapes import DAMAGE, SOLID_KINDS, LeftOut, Shapes, moved, turned
from .loaders import MeshModel, MeshPart
from .step_text import Enum, Ref, StepFile, read_bytes

EXTENSIONS = (".ifc", ".ifczip")
MANY = 2500  # more elements than this: one model for each storey and type

# not shown as things: rooms, holes, grids, notes ("" : not worth a word)
_SKIP = {"IFCOPENINGELEMENT": "", "IFCOPENINGSTANDARDCASE": "", "IFCSPACE": "room", "IFCGRID": "grid",
         "IFCANNOTATION": "note or line", "IFCVIRTUALELEMENT": "virtual element", "IFCVOIDINGFEATURE": "",
         "IFCSPATIALZONE": "zone", "IFCBUILDING": "", "IFCBUILDINGSTOREY": "", "IFCPROJECT": "", "IFCPORT": "",
         "IFCDISTRIBUTIONPORT": "", "IFCEXTERNALSPATIALELEMENT": ""}
_COLOURS = {"IfcWall": (222, 216, 204), "IfcSlab": (186, 186, 182), "IfcRoof": (158, 84, 66),
            "IfcColumn": (196, 196, 192), "IfcBeam": (176, 178, 182), "IfcDoor": (140, 98, 62),
            "IfcWindow": (150, 186, 206), "IfcCurtainWall": (150, 186, 206), "IfcStair": (190, 188, 182),
            "IfcFurniture": (170, 132, 92), "IfcRailing": (120, 124, 130), "IfcMember": (150, 152, 156),
            "IfcPlate": (170, 194, 206), "IfcCovering": (230, 228, 222)}
_PLAIN = (200, 200, 200)


@dataclass(eq=False)
class Element:
    name: str
    type: str  # an ifc_export.TYPES class
    storey: str
    parts: list  # loaders.MeshPart, shared by the elements that have the same shape
    matrix: np.ndarray  # 4x4, the parts to the file's own metres


@dataclass(eq=False)
class IfcModel:
    name: str
    schema: str = ""
    elements: list = field(default_factory=list)
    storeys: list = field(default_factory=list)  # names, the lowest first
    left_out: Counter = field(default_factory=Counter)  # what -> how many

    def note(self) -> str:
        """What was left out, in words ("" when nothing was)."""
        rows = [f"{n:,} {many_words(w, n)}" for w, n in self.left_out.most_common()]
        return "Left out: " + ", ".join(rows) if rows else ""


def many_words(words: str, n: int) -> str:
    """"damaged shape" -> "damaged shapes" (the first noun before a bracket, "by", "in" or "without")."""
    if n == 1:
        return words
    for stop in (" (", " by ", " in ", " without ", " that ", " of ", " with ", " or "):
        if stop in words:
            at = words.index(stop)
            return words[:at] + "s" + words[at:]
    return words + "s"


# =========================================================================== reading
def _types() -> dict:
    from .ifc_export import PROXY, TYPES

    out = {t.upper(): t for t in TYPES}
    out.update({"IFCFURNISHINGELEMENT": "IfcFurniture", "IFCSYSTEMFURNITUREELEMENT": "IfcFurniture",
                "IFCSTAIRFLIGHT": "IfcStair", "IFCRAMPFLIGHT": "IfcRamp", "IFCSITE": "IfcGeographicElement",
                "IFCCIVILELEMENT": "IfcGeographicElement", "IFCBUILDINGELEMENTPROXY": PROXY})
    return out


def type_of(kind: str) -> str:
    """The app's element type for an IFC class as the file writes it ("IFCWALLSTANDARDCASE" -> "IfcWall")."""
    from .ifc_export import PROXY

    return _types().get(kind.removesuffix("STANDARDCASE").removesuffix("ELEMENTEDCASE"), PROXY)


def _is_product(s: StepFile, i) -> bool:
    a = s.args(i)
    return (len(a) >= 7 and isinstance(a[0], str) and not isinstance(a[0], Enum)
            and (a[5] is None or isinstance(a[5], Ref) and "PLACEMENT" in s.kind(a[5]))
            and isinstance(a[6], Ref) and s.kind(a[6]).startswith("IFCPRODUCT"))


def _body_items(s: StepFile, shape) -> list:
    """The items of the representation that shows the thing as a solid."""
    reps = s.refs(shape, 2)
    named = {}
    for r in reps:
        named.setdefault(str(s.get(r, 1, "")).lower(), r)
    for want in ("body", "facetation", "body-fallback", "tessellation"):
        if want in named:
            return s.refs(named[want], 3)
    for r in reps:
        if str(s.get(r, 1, "")).lower() in ("axis", "footprint", "box", "annotation", "clearance", "profile", "plan",
                                            "cog", "surveypoints", "lighting"):
            continue
        items = s.refs(r, 3)
        if any(s.kind(x) in SOLID_KINDS for x in items):
            return items
    return []


class _Tree:
    """Which storey each thing is on: a part of something is where the whole is, a window where its wall is."""

    def __init__(self, s: StepFile):
        def number(i):
            z = s.get(Ref(i), 9, 0)
            return float(z) if isinstance(z, (int, float)) else 0.0

        self.on, self.whole, self.voids, self.names = {}, {}, {}, {}
        for i in s.of("IFCRELCONTAINEDINSPATIALSTRUCTURE"):
            for e in s.refs(Ref(i), 4):
                self.on[e] = s.get(Ref(i), 5)
        for i in s.of("IFCRELAGGREGATES", "IFCRELNESTS"):
            for e in s.refs(Ref(i), 5):
                self.whole[e] = s.get(Ref(i), 4)
        for i in s.of("IFCRELVOIDSELEMENT"):
            if isinstance(s.get(Ref(i), 5), Ref):
                self.voids.setdefault(s.get(Ref(i), 4), []).append(s.get(Ref(i), 5))
            self.whole.setdefault(s.get(Ref(i), 5), s.get(Ref(i), 4))
        for i in s.of("IFCRELFILLSELEMENT"):
            self.whole.setdefault(s.get(Ref(i), 5), s.get(Ref(i), 4))
        for i in sorted(s.of("IFCBUILDINGSTOREY"), key=number):
            stem = str(s.get(Ref(i), 2) or s.get(Ref(i), 7) or "").strip()[:80] or f"Storey {len(self.names) + 1}"
            name, n = stem, 2
            while name in self.names.values():  # two storeys of the same name stay two
                name, n = f"{stem} ({n})", n + 1
            self.names[i] = name

    def storey(self, e) -> str:
        for _ in range(30):
            if e in self.names:
                return self.names[e]
            e = self.on.get(e, self.whole.get(e))
            if e is None:
                break
        return ""


def read_ifc(path) -> IfcModel:
    """The elements of an IFC file. ValueError, in plain words, when it can't be read."""
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"{path.name} was not found.")
    s = StepFile(read_bytes(path), path.name)
    if not s.schema.startswith("IFC") and not s.of("IFCPROJECT"):
        raise ValueError(f"{path.name} is a STEP file but not an IFC one ({s.schema or 'it names no schema'}).")
    try:
        r, tree = Shapes(s), _Tree(s)
    except DAMAGE as e:
        raise ValueError(f"{path.name} is damaged and can't be read.") from e
    out = IfcModel(path.stem, s.schema, storeys=list(tree.names.values()))
    for p in s.of("IFCPROJECT")[:1]:
        out.name = str(s.get(Ref(p), 2) or s.get(Ref(p), 5) or path.stem).strip()[:120] or path.stem
    shared: dict = {}  # shape and colours -> (parts, shift)
    for kind in s.kinds():
        if kind.startswith(("IFCREL", "IFCPROPERTY", "IFCCARTESIAN", "IFCDIRECTION")) or kind.endswith(("TYPE", "STYLE")):
            continue
        ids = s.of(kind)
        if kind in _SKIP:
            if _SKIP[kind]:
                out.left_out[_SKIP[kind]] += len(ids)
            continue
        if not any(_is_product(s, Ref(i)) for i in ids[:50]) and not (kind in ("IFCSITE",) or "ELEMENT" in kind):
            continue
        typ = type_of(kind)
        for i in map(Ref, ids):
            if _is_product(s, i):
                try:
                    _element(s, r, tree, i, typ, shared, out)
                except (LeftOut, *DAMAGE):
                    out.left_out["thing without a readable shape"] += 1
    out.left_out.update(r.left)
    if s.broken:
        out.left_out["damaged line"] += s.broken
    if not out.elements:
        raise ValueError(f"{path.name} has no walls, slabs or other things with a shape that can be shown. {out.note()}"
                         .strip())
    return out


def _element(s, r: Shapes, tree: _Tree, i, typ: str, shared: dict, out: IfcModel) -> None:
    items = _body_items(s, s.get(i, 6))
    if not items:
        return
    place = r.placement(s.get(i, 5))
    rgb = r.material_colour.get(i) or r.material_colour.get(tree.whole.get(i))
    holes = tree.voids.get(i)
    key, over = (tuple(items), rgb, typ), None
    if not holes and len(items) == 1 and s.kind(items[0]) == "IFCMAPPEDITEM":
        # the same window many times: its shape is kept once and only the placement differs
        source = s.get(items[0], 0)
        m = r.operator(s.get(items[0], 1)) @ np.linalg.inv(r.axes(s.get(source, 0)))
        if np.allclose(m[:3, :3] @ m[:3, :3].T, np.eye(3), atol=1e-6) and np.linalg.det(m[:3, :3]) > 0:
            over = r.styles.get(items[0])
            key, place = ("map", source, over, rgb, typ), place @ m
            items = s.refs(s.get(source, 1), 3)
    got = shared.get(key) if not holes else None
    if got is None:
        rows = r.items(items)
        if holes:
            rows = _with_holes(r, s, rows, holes, place)
        got = _parts(rows, over, rgb or _COLOURS.get(typ, _PLAIN))
        if not holes:
            shared[key] = got
    parts, shift = got
    m = place.copy()
    m[:3, 3] = moved(place, shift[None])[0]
    if not parts or not np.all(np.isfinite(m)):
        out.left_out["thing without a readable shape"] += 1
        return
    out.elements.append(Element(str(s.get(i, 2) or "").strip()[:120], typ, tree.storey(i), parts, m))


def _with_holes(r: Shapes, s: StepFile, rows, openings, place) -> list:
    """*rows* (in the axes *place*) with the holes of *openings* cut in them."""
    back, cutters = np.linalg.inv(place), []
    for o in openings:
        m = back @ r.placement(s.get(o, 5))
        cutters += [(moved(m, V), turned(F, m)) for V, F, _c in r.items(_body_items(s, s.get(o, 6)))]
    return r.combined("subtract", rows, cutters)


def _parts(rows, over, plain) -> tuple:
    """(MeshParts with one colour each, their shift): the shape with the middle of its base at 0, 0, 0."""
    by: dict = {}
    for V, F, c in rows:
        by.setdefault(tuple(over or c or plain), []).append((V, F))
    parts = []
    for c, meshes in by.items():
        V, F, at = [], [], 0
        for v, f in meshes:
            used, inv = np.unique(f, return_inverse=True)
            V.append(v[used])
            F.append(inv.reshape(-1, 3) + at)
            at += len(used)
        parts.append((c, np.vstack(V), np.vstack(F).astype(np.int64)))
    if not parts:
        return [], np.zeros(3)
    allv = np.vstack([v for _c, v, _f in parts])
    lo, hi = allv.min(axis=0), allv.max(axis=0)
    base = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    return [MeshPart(v - base, f, color=c, name="") for c, v, f in parts], base


# =========================================================================== into the design
def joined(model: IfcModel) -> list:
    """The elements as one for each storey and type: for files with very many."""
    from .ifc_export import TYPES

    by: dict = {}
    for e in model.elements:
        by.setdefault((e.storey, e.type), []).append(e)
    out = []
    for (storey, typ), rows in by.items():
        parts, base = _parts([(moved(e.matrix, p.vertices), turned(p.faces, e.matrix), p.color)
                              for e in rows for p in e.parts], None, _PLAIN)
        m = np.eye(4)
        m[:3, 3] = base
        out.append(Element(f"{TYPES.get(typ, typ)} ({len(rows):,})", typ, storey, parts, m))
    return out


def bounds(elements) -> tuple:
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for e in elements:
        for p in e.parts:
            a, b = p.vertices.min(axis=0), p.vertices.max(axis=0)
            c = moved(e.matrix, [[x, y, z] for x in (a[0], b[0]) for y in (a[1], b[1]) for z in (a[2], b[2])])
            lo, hi = np.minimum(lo, c.min(axis=0)), np.maximum(hi, c.max(axis=0))
    return lo, hi


def as_mesh(path) -> MeshModel:
    """The whole file as one mesh model (loaders.load_mesh: the places that want one thing from a file)."""
    model = read_ifc(path)
    parts, base = _parts([(moved(e.matrix, p.vertices), turned(p.faces, e.matrix), p.color)
                          for e in model.elements for p in e.parts], None, _PLAIN)
    return MeshModel(parts=parts, offset=base, source=str(path), note=model.note())


def add_to_project(prj, model: IfcModel, source: str = "", position=None) -> list:
    """Put the elements in the design as models, grouped by storey, in one undo step: where Import 3D model would put
    them (the middle at 0, 0 in an empty scene, else beside what is there). Returns the new models."""
    from .groups import Group
    from .ifc_export import TYPES
    from .project import MODEL_GAP, ModelObject

    rows = model.elements if len(model.elements) <= MANY else joined(model)
    lo, hi = bounds(rows)
    if position is None:
        sb = prj.scene_bounds()
        position = (0.0, 0.0, 0.0) if sb is None else (float(sb[1][0]) + MODEL_GAP + (hi[0] - lo[0]) / 2,
                                                       float(sb[0][1] + sb[1][1]) / 2, 0.0)
    shift = np.asarray(position, float) - ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2])
    prj.checkpoint()
    new, on, count = [], {}, Counter()
    taken, next_id = {m.name for m in prj.models}, prj._next_model_id()
    for e in rows:
        stem = e.name or TYPES.get(e.type, "Thing").split(" (")[0]
        name = stem
        while name in taken:
            count[stem] += 1
            name = f"{stem} {count[stem] + 1}"
        taken.add(name)
        m = e.matrix.copy()
        m[:3, 3] += shift
        mo = ModelObject(id=next_id, name=name, parts=list(e.parts), matrix=m, layer=prj.current_layer, source=source)
        next_id += 1
        prj.models.append(mo)
        new.append(mo)
        on.setdefault(e.storey, []).append(mo.id)
        prj.ifc_types["model", mo.id] = e.type
    if len(new) < 2:
        return new
    axes = np.eye(4)
    axes[:3, 3] = position
    top = Group(id=prj._next_group_id(), name=model.name, matrix=axes.copy())
    prj.groups.append(top)
    order = {n: k for k, n in enumerate(model.storeys)}
    for storey, mids in sorted(on.items(), key=lambda row: order.get(row[0], -1)):
        if not storey or len(on) == 1:
            top.models += mids
        else:
            prj.groups.append(Group(id=prj._next_group_id(), name=storey, parent=top.id, models=mids,
                                    matrix=axes.copy()))
    return new


def summary(model: IfcModel) -> str:
    """"12 things on 2 storeys: 4 × Wall, 2 × Slab or floor": what came in, the most first."""
    from .ifc_export import TYPES

    count = Counter(e.type for e in model.elements)
    n, levels = len(model.elements), len({e.storey for e in model.elements if e.storey})
    rows = ", ".join(f"{k:,} × {TYPES.get(t, t)}" for t, k in count.most_common(6))
    return (f"{n:,} thing{'' if n == 1 else 's'}" + (f" on {levels} storeys" if levels > 1 else "") + f": {rows}"
            + (" …" if len(count) > 6 else ""))


@dataclass(eq=False)
class Imported:
    models: list  # the new project.ModelObjects
    file: IfcModel
    joined: bool  # too many things for one model each


def bring_in(prj, path) -> Imported:
    """Read the file and put its things in the design (one undo step)."""
    model = read_ifc(path)
    return Imported(add_to_project(prj, model, str(path)), model, len(model.elements) > MANY)
