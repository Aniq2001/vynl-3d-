"""An AutoCAD drawing "everything as drawn": what dxf_import leaves out of the buildings-from-outlines import (no Qt).

* Lines, polylines, arcs, circles, ellipses and splines become free 3D lines (lines3d.py) at their own heights; with a
  thickness (AutoCAD's extrusion) they become the faces it draws.
* 3D faces, polyface and polygon meshes, meshes, filled quads and solids with flat sides become models.
* Blocks become components, every insert a copy of it. What a block has on layer 0, or coloured "by block", takes the
  insert's layer and colour, so a block used on two layers can make two components.
* Layers become tags with their colour, on or off as in the drawing.
* Text becomes text labels, linear dimensions dimensions that stay in the model.

:func:`collect` reads, :func:`bring_in` puts it in a design (one undo step). Huge drawings are held to the MAX_ numbers
below; what does not come in is counted by kind in ``left_out``."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import structured_in as tree
from .dxf_import import DEFAULT_COLOR, MAX_BLOCK_DEPTH, _flatten

SEPARATE = 400  # so many lines stay separate things; a drawing with more has one thing for each layer and colour
MAX_PIECES = 300_000  # straight pieces of lines
MAX_TRIANGLES = 600_000
MAX_COPIES = 1_500  # groups and component copies; the other inserts come in as plain lines and faces
MAX_TEXTS = 500
MAX_VISITS = 200_000  # inserts looked into, for a drawing whose blocks hold blocks that hold blocks ...

LINE_NAMES = {"LINE": "Line", "ARC": "Arc", "CIRCLE": "Circle", "ELLIPSE": "Ellipse", "SPLINE": "Curve",
              "LWPOLYLINE": "Polyline", "POLYLINE": "Polyline", "HELIX": "Helix"}
TAKEN_APART = {"LEADER", "MLINE", "MULTILEADER", "MLEADER", "DIMENSION", "ARC_DIMENSION", "LARGE_RADIAL_DIMENSION"}
LEFT_OUT = {"HATCH": "hatches", "MPOLYGON": "hatches", "POINT": "points", "IMAGE": "pictures", "WIPEOUT": "wipeouts",
            "VIEWPORT": "", "ATTDEF": "", "OLE2FRAME": "embedded objects", "XLINE": "endless lines",
            "RAY": "endless lines", "ACAD_TABLE": "tables", "BODY": "curved solids", "3DSOLID": "curved solids",
            "REGION": "curved solids", "SURFACE": "curved solids", "SHAPE": "shapes of a font",
            "TOLERANCE": "tolerances", "PDFUNDERLAY": "underlays", "DWFUNDERLAY": "underlays",
            "DGNUNDERLAY": "underlays", "LIGHT": "", "SUN": ""}


@dataclass
class Contents:
    """What collect() found, in metres and in the drawing's own coordinates."""

    top: tree.Level = field(default_factory=tree.Level)
    shared: dict = field(default_factory=dict)  # key -> structured_in.Shared
    texts: list = field(default_factory=list)  # (text, point)
    dims: list = field(default_factory=list)  # (a, b, offset, text)
    layers: list = field(default_factory=list)  # (name, colour, visible) of the layers with something on them
    left_out: Counter = field(default_factory=Counter)
    counts: Counter = field(default_factory=Counter)  # "lines", "models", "texts", "dimensions"

    def __bool__(self):
        return bool(tree.holds_something(self.top, self.shared) or self.texts or self.dims)

    def bounds(self):
        pts = [np.asarray(p, float) for _t, p in self.texts] + [np.asarray(q, float) for d in self.dims for q in d[:2]]
        b = tree.bounds(self.top, self.shared)
        if b is not None:
            pts += list(b)
        return (np.min(pts, axis=0), np.max(pts, axis=0)) if pts else None

    def said(self) -> str:
        """"12 hatches and 3 points": what did not come in ("" when all did)."""
        return tree.counted(self.left_out)


def _matrix(insert, scale: float) -> np.ndarray:
    """The insert's placement as our 4x4 (columns), for block points that are in metres already."""
    m = np.array(list(insert.matrix44()), float).reshape(4, 4).T
    m[:3, 3] *= scale
    return m


class _Rows:
    """Lines and faces of one level, before they become things."""

    def __init__(self):
        self.lines = []  # (layer, colour, kind, points, closed)
        self.solids = []  # (layer, colour, name, vertices, faces): each a thing of its own
        self.loose = {}  # (layer, colour) -> [(vertices, faces)]


class _Reader:
    def __init__(self, drawing, layers, scale: float):
        self.doc = drawing.doc
        self.scale = float(scale)
        self.layers = None if layers is None else set(layers)
        self.info = drawing.layers
        self.out = Contents()
        self.pieces = self.triangles = self.visits = 0
        self.flags = {}  # block name -> (something on layer 0, something "by block", text or dimension in it)
        self.keys = {}  # (block, layer, colour) -> key of the shared component, None when nothing is in it
        self.sizes = {}  # key -> groups and copies in it
        self.on = {}
        self.measured = set()  # handles of the dimensions that came in as dimensions

    # ------------------------------------------------------------------ layers and colours
    def colour_of_layer(self, name):
        lay = self.info.get(name)
        return tuple(lay.color) if lay is not None else DEFAULT_COLOR

    def look(self, e, layer, colour) -> tuple:
        """(layer, colour) an entity shows with, inside an insert on *layer* drawn in *colour* (None: no insert)."""
        from ezdxf import colors

        own = e.dxf.get("layer", "0") or "0"
        name = layer if layer is not None and own == "0" else own
        if e.dxf.hasattr("true_color"):
            return name, tuple(int(c) for c in colors.int2rgb(e.dxf.true_color))
        aci = int(e.dxf.get("color", 256))
        if aci == 0 and colour is not None:
            return name, colour
        if 1 <= aci <= 255 and aci != 7:
            return name, tuple(int(c) for c in colors.aci2rgb(aci))
        return name, (DEFAULT_COLOR if aci in (7, 0) else self.colour_of_layer(name))

    def wanted(self, name) -> bool:
        return self.layers is None or name in self.layers

    def block(self, insert):
        try:
            return insert.block()
        except Exception:  # noqa: BLE001 - a name the drawing does not have
            return None

    def block_flags(self, name, path=()) -> tuple:
        if name in self.flags:
            return self.flags[name]
        block = self.doc.blocks.get(name)
        zero = by_block = words = False
        if block is not None and name not in path and len(path) < 64:
            for e in block:
                zero |= (e.dxf.get("layer", "0") or "0") == "0"
                by_block |= int(e.dxf.get("color", 256)) == 0
                kind = e.dxftype()
                if kind == "INSERT":
                    z, b, w = self.block_flags(e.dxf.get("name", ""), (*path, name))
                    zero, by_block, words = zero or z, by_block or b, words or w or bool(e.attribs)
                words |= kind in ("TEXT", "MTEXT") or kind in TAKEN_APART
        self.flags[name] = (zero, by_block, words)
        return self.flags[name]

    # ------------------------------------------------------------------ one entity
    def entity(self, rows: _Rows, e, layer, colour, matrix, depth=0):
        """An entity that is no insert and no text into *rows*, its points placed by *matrix* (None: as they are)."""
        kind = e.dxftype()
        name, rgb = self.look(e, layer, colour)
        if not self.wanted(name):
            return
        try:
            if kind in TAKEN_APART and depth < 4:
                for sub in e.virtual_entities():
                    if sub.dxftype() in ("TEXT", "MTEXT"):
                        continue  # words() has them
                    if sub.dxftype() == "INSERT":
                        continue  # an arrow head
                    self.entity(rows, sub, name, rgb, matrix, depth + 1)
                return
            if kind == "3DFACE":
                q = [np.array(v.xyz, float) for v in e.wcs_vertices()]
                return self.faces(rows, name, rgb, None, *_fan([q]), matrix)
            if kind in ("SOLID", "TRACE"):
                q = np.array([v.xyz for v in e.wcs_vertices()], float)
                v, f = _fan([list(q)])
                t = _thick(e)
                return self.faces(rows, name, rgb, None, *((v, f) if t is None else _walls(q, True, t, True)), matrix)
            if kind == "POLYLINE" and (e.is_poly_face_mesh or e.is_polygon_mesh):
                return self.faces(rows, name, rgb, "Mesh", *_mesh_of(e), matrix)
            if kind == "MESH":
                return self.faces(rows, name, rgb, "Mesh", *_mesh_of(e), matrix)
            if kind in ("3DSOLID", "BODY", "REGION"):
                v, f = _solid_of(e)
                if not len(f):
                    self.out.left_out["curved solids"] += 1
                    return None
                return self.faces(rows, name, rgb, "Solid", v, f, matrix)
            if kind in LINE_NAMES:
                return self.line(rows, name, rgb, kind, e, matrix)
        except Exception:  # noqa: BLE001 - one broken thing must not stop the drawing
            self.out.left_out["broken things"] += 1
            return None
        what = LEFT_OUT.get(kind, "things of other kinds")
        if what:
            self.out.left_out[what] += 1

    def line(self, rows, name, rgb, kind, e, matrix):
        from ezdxf import path as dxfpath

        from . import lines3d

        p = dxfpath.make_path(e)
        if not len(p):
            self.out.left_out["broken things"] += 1
            return
        pts = _flatten(p)
        thick = _thick(e)
        if thick is not None:
            closed = bool(p.is_closed)
            return self.faces(rows, name, rgb, None, *_walls(pts, closed, thick, False), matrix)
        pts = self.placed(pts, matrix)
        try:
            pts, closed = lines3d.clean_run(pts, bool(p.is_closed))
        except ValueError:  # no length
            self.out.left_out["lines without a length"] += 1
            return
        n = len(pts) if closed else len(pts) - 1
        if self.pieces + n > MAX_PIECES:
            self.out.left_out["lines past the limit"] += 1
            return
        self.pieces += n
        self.used(name)
        rows.lines.append((name, rgb, LINE_NAMES[kind], pts, closed))

    def faces(self, rows, name, rgb, thing, v, f, matrix):
        v, f = np.asarray(v, float).reshape(-1, 3), np.asarray(f, np.int64).reshape(-1, 3)
        if len(f):
            good = np.isfinite(v).all(axis=1)[f].all(axis=1)
            t = v[f]
            good &= np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) > 1e-12
            f = f[good]
        if not len(f):
            self.out.left_out["faces without an area"] += 1
            return
        if self.triangles + len(f) > MAX_TRIANGLES:
            self.out.left_out["meshes past the limit" if thing else "faces past the limit"] += 1
            return
        self.triangles += len(f)
        self.used(name)
        if matrix is not None and np.linalg.det(matrix[:3, :3]) < 0:
            f = f[:, ::-1]
        v = self.placed(v, matrix)
        if thing:
            rows.solids.append((name, rgb, thing, v, f))
        else:
            rows.loose.setdefault((name, rgb), []).append((v, f))

    def placed(self, pts, matrix):
        pts = np.asarray(pts, float) * self.scale
        return pts if matrix is None else pts @ matrix[:3, :3].T + matrix[:3, 3]

    def used(self, name):
        if name not in self.on:
            lay = self.info.get(name)
            self.on[name] = (name, self.colour_of_layer(name), True if lay is None else lay.visible)

    # ------------------------------------------------------------------ blocks
    def inserts(self, e):
        """The insert, or each of the copies of one with rows and columns (bounded)."""
        if int(e.dxf.get("row_count", 1) or 1) * int(e.dxf.get("column_count", 1) or 1) <= 1:
            return [e]
        out = []
        for one in e.multi_insert():
            out.append(one)
            if len(out) >= MAX_COPIES:
                break
        return out

    def component(self, insert, layer, colour, path) -> str | None:
        """The shared component an insert is a copy of, read the first time it is needed; None: nothing in it."""
        name = insert.dxf.get("name", "")
        zero, by_block, _words = self.block_flags(name)
        key = (name, layer if zero else None, colour if by_block else None)
        if key in self.keys:
            return self.keys[key]
        block = self.doc.blocks.get(name)
        if block is None or name in path or len(path) >= MAX_BLOCK_DEPTH:
            return None
        self.keys[key] = None
        level = self.level(block, layer, colour, (*path, name), separate=0)
        if tree.holds_something(level, self.out.shared):
            k = f"{len(self.out.shared)}:{name}"
            label = name.strip() or "Block"
            self.out.shared[k] = tree.Shared(label.lstrip("*") or "Block", level)
            self.keys[key] = k
            self.sizes[k] = 1 + sum(self.sizes.get(c, 1) for c, _n, _m in level.copies)
        return self.keys[key]

    def flatten(self, rows, insert, layer, colour, matrix, path):
        """An insert as plain lines and faces (when there are too many copies)."""
        self.visits += 1
        block = self.block(insert)
        name = insert.dxf.get("name", "")
        if block is None or name in path or len(path) >= MAX_BLOCK_DEPTH or self.visits > MAX_VISITS:
            self.out.left_out["blocks that could not be placed"] += 1
            return
        here = _matrix(insert, self.scale)
        here = here if matrix is None else matrix @ here
        for e in block:
            if self.pieces >= MAX_PIECES and self.triangles >= MAX_TRIANGLES:
                self.out.left_out["blocks past the limit"] += 1
                return
            if e.dxftype() == "INSERT":
                name_, rgb = self.look(e, layer, colour)
                for one in self.inserts(e):
                    self.flatten(rows, one, name_, rgb, here, (*path, name))
            elif e.dxftype() not in ("TEXT", "MTEXT", "ATTDEF"):
                self.entity(rows, e, layer, colour, here)

    def level(self, entities, layer, colour, path, separate: int) -> tree.Level:
        rows, level = _Rows(), tree.Level()
        budget = MAX_COPIES if not path else None
        for e in entities:
            kind = e.dxftype()
            if kind == "INSERT":
                name, rgb = self.look(e, layer, colour)
                for one in self.inserts(e):
                    if self.block(one) is None:
                        self.out.left_out["blocks missing from the file"] += 1
                        continue
                    key = self.component(one, name, rgb, path)
                    if key is None:
                        continue
                    cost = self.sizes[key]
                    if budget is not None and cost > budget:
                        self.flatten(rows, one, name, rgb, None, path)
                        self.out.counts["flat blocks"] += 1
                        continue
                    if budget is not None:
                        budget -= cost
                    try:
                        m = _matrix(one, self.scale)
                        ok = np.isfinite(m).all() and abs(np.linalg.det(m[:3, :3])) > 1e-12
                    except Exception:  # noqa: BLE001
                        ok = False
                    if not ok:  # flattened to nothing: a scale of 0
                        self.out.left_out["blocks that could not be placed"] += 1
                        continue
                    level.copies.append((key, "", m))
            elif kind not in ("TEXT", "MTEXT", "ATTDEF"):
                if kind == "DIMENSION" and not path and self.dimension(e):
                    continue
                self.entity(rows, e, layer, colour, None)
        self.things(rows, level, separate)
        return level

    def things(self, rows, level, separate):
        from .lines3d import PART_NAME, line_parts
        from .loaders import MeshPart

        many = len(rows.lines) > separate
        groups: dict = {}
        for i, (name, rgb, kind, pts, closed) in enumerate(rows.lines):
            groups.setdefault((name, rgb) if many else i, (name, rgb, kind, []))[3].append((pts, closed))
        for name, rgb, kind, runs in groups.values():
            label = kind if not many else ("Lines" if name == "0" else f"{name} lines")
            parts = line_parts(runs, rgb)
            it = tree.make_item(label, parts, name)
            assert all(p.name == PART_NAME for p in it.parts)
            level.items.append(it)
        self.out.counts["lines"] += len(rows.lines)
        for name, rgb, thing, v, f in rows.solids:
            level.items.append(tree.make_item(thing, [MeshPart(v, f, color=rgb, name=thing)], name))
        for (name, rgb), pieces in rows.loose.items():
            base, V, F = 0, [], []
            for v, f in pieces:
                V.append(v)
                F.append(f + base)
                base += len(v)
            label = "Faces" if name == "0" else f"{name} faces"
            level.items.append(tree.make_item(label, [MeshPart(np.vstack(V), np.vstack(F), color=rgb, name=label)],
                                              name))
        self.out.counts["models"] += len(rows.solids) + len(rows.loose)

    # ------------------------------------------------------------------ words and dimensions
    def words(self, entities, layer, colour, matrix, path=()):
        """The texts of the drawing, also those inside blocks, where each copy shows them."""
        for e in entities:
            kind = e.dxftype()
            if kind == "INSERT":
                name, rgb = self.look(e, layer, colour)
                block_name = e.dxf.get("name", "")
                for a in e.attribs:
                    if not a.is_invisible:
                        self.word(a, name, rgb, matrix)
                if not self.block_flags(block_name)[2] or block_name in path or len(path) >= MAX_BLOCK_DEPTH:
                    continue
                for one in self.inserts(e):
                    self.visits += 1
                    block = self.block(one)
                    if block is None or self.visits > MAX_VISITS:
                        continue
                    try:
                        here = _matrix(one, self.scale)
                    except Exception:  # noqa: BLE001
                        continue
                    self.words(block, name, rgb, here if matrix is None else matrix @ here, (*path, block_name))
            elif kind in ("TEXT", "MTEXT"):
                self.word(e, layer, colour, matrix)
            elif kind in TAKEN_APART and (path or e.dxf.get("handle") not in self.measured):
                try:
                    for sub in e.virtual_entities():
                        if sub.dxftype() in ("TEXT", "MTEXT"):
                            self.word(sub, *self.look(e, layer, colour), matrix)
                except Exception:  # noqa: BLE001
                    pass

    def word(self, e, layer, colour, matrix):
        name, _rgb = self.look(e, layer, colour)
        lay = self.info.get(name)
        if not self.wanted(name):
            return
        try:
            text = " ".join(str(e.plain_text()).split())
            p = e.dxf.insert
            if e.dxftype() != "MTEXT":
                p = e.ocs().to_wcs(p)
            p = self.placed(np.array([p.xyz], float), matrix)[0]
        except Exception:  # noqa: BLE001
            self.out.left_out["broken things"] += 1
            return
        if not text:
            return
        if not np.isfinite(p).all():
            self.out.left_out["broken things"] += 1
        elif lay is not None and not lay.visible:
            self.out.left_out["texts on layers that are off"] += 1
        elif len(self.out.texts) >= MAX_TEXTS:
            self.out.left_out["texts past the limit"] += 1
        else:
            self.out.texts.append((text, p))

    def dimension(self, e) -> bool:
        """A linear dimension as one that stays in the model. False: draw its lines instead."""
        name, _rgb = self.look(e, None, None)
        if not self.wanted(name) or not _linear(e) or len(self.out.dims) >= MAX_TEXTS:
            return False
        lay = self.info.get(name)
        if lay is not None and not lay.visible:
            return False
        from . import dimensions as dims

        a, b, at = (np.array(e.dxf.get(k).xyz, float) * self.scale for k in ("defpoint2", "defpoint3", "defpoint"))
        turned = int(e.dimtype) == 0
        ab = b - a
        if not np.isfinite([a, b, at]).all() or np.linalg.norm(ab) < 1e-6:
            return False
        if turned:  # "rotated": measured along its own direction; the same as from a to b only when that is the same
            ang = np.radians(float(e.dxf.get("angle", 0.0)))
            u = np.array([np.cos(ang), np.sin(ang), 0.0])
            if abs(abs(float(u @ ab)) / np.linalg.norm(ab) - 1.0) > 1e-6:
                return False
        self.measured.add(e.dxf.get("handle"))
        text = str(e.dxf.get("text", "") or "")
        self.out.dims.append((a, b, dims.offset_towards(a, b, at), "" if text == "<>" else text.strip()))
        return True


def _linear(e) -> bool:
    return (e.dxftype() == "DIMENSION" and int(e.dimtype) in (0, 1)
            and all(e.dxf.hasattr(k) for k in ("defpoint", "defpoint2", "defpoint3")))


def _thick(e) -> np.ndarray | None:
    """AutoCAD's thickness as a vector, None without one."""
    if not e.dxf.is_supported("thickness"):
        return None
    t = float(e.dxf.get("thickness", 0.0) or 0.0)
    if abs(t) < 1e-12 or not np.isfinite(t):
        return None
    n = np.array(e.dxf.get("extrusion", (0, 0, 1)), float)
    return n / (np.linalg.norm(n) or 1.0) * t


def _fan(polys) -> tuple:
    """(V, F) of flat faces with 3 or 4 corners (a repeated corner is left out)."""
    V, F = [], []
    for q in polys:
        keep = [p for i, p in enumerate(q) if not any(np.allclose(p, o, atol=1e-12) for o in q[:i])]
        n = len(V)
        V += keep
        F += [(n, n + i, n + i + 1) for i in range(1, len(keep) - 1)]
    return np.array(V, float).reshape(-1, 3), np.array(F, np.int64).reshape(-1, 3)


def _walls(pts, closed, thick, capped) -> tuple:
    """(V, F) of the faces an outline with a thickness stands for; *capped* with its top and bottom (a filled quad)."""
    pts = np.asarray(pts, float)
    if closed and len(pts) > 2 and np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    n = len(pts)
    V = np.vstack([pts, pts + thick])
    a = np.arange(n if closed else n - 1)
    b = (a + 1) % n
    F = np.vstack([np.column_stack([a, b, b + n]), np.column_stack([a, b + n, a + n])])
    if capped and n >= 3:
        fan = np.array([(0, i, i + 1) for i in range(1, n - 1)], np.int64)
        F = np.vstack([F, fan[:, ::-1], fan + n])
    return V, F


def _mesh_of(e) -> tuple:
    from ezdxf.render import MeshBuilder

    mb = MeshBuilder.from_mesh(e) if e.dxftype() == "MESH" else MeshBuilder.from_polyface(e)
    return _triangles(mb)


def _triangles(mb) -> tuple:
    v = np.array([(p.x, p.y, p.z) for p in mb.vertices], float).reshape(-1, 3)
    quick = all(len(f) == 3 for f in mb.faces)
    if quick:
        return v, np.array([tuple(f) for f in mb.faces], np.int64).reshape(-1, 3)
    from ezdxf.render import MeshTransformer

    out = MeshBuilderLike(MeshTransformer.from_builder(mb))
    return out.vertices, out.faces


class MeshBuilderLike:
    """Faces with more corners cut into triangles (bent ones and ones with a dent too)."""

    def __init__(self, mb):
        V, F = [], []
        for face in mb.tessellation(max_vertex_count=3):
            face = list(face)
            if len(face) == 3:
                n = len(V)
                V += [(p.x, p.y, p.z) for p in face]
                F.append((n, n + 1, n + 2))
        self.vertices, self.faces = np.array(V, float).reshape(-1, 3), np.array(F, np.int64).reshape(-1, 3)


def _solid_of(e) -> tuple:
    """(V, F) of a solid whose faces are all flat; empty for one with round faces or in a form ezdxf can't read."""
    from ezdxf.acis import api as acis

    V, F, base = [np.zeros((0, 3))], [np.zeros((0, 3), np.int64)], 0
    for body in acis.load_dxf(e):
        for mb in acis.mesh_from_body(body):
            v, f = _triangles(mb)
            V.append(v)
            F.append(f + base)
            base += len(v)
    return np.vstack(V), np.vstack(F)


def collect(drawing, layers=None, unit_scale: float = 1.0) -> Contents:
    """Everything on *layers* (None: all) of a dxf_import.DxfDrawing, in metres. Changes nothing."""
    if getattr(drawing, "doc", None) is None:
        raise ValueError("Read the drawing again: only its outlines are known.")
    r = _Reader(drawing, layers, unit_scale)
    space = r.doc.modelspace()
    r.out.top = r.level(space, None, None, (), SEPARATE)
    r.words(space, None, None, None)
    r.out.layers = sorted(r.on.values(), key=lambda row: row[0].lower())
    r.out.counts["texts"], r.out.counts["dimensions"] = len(r.out.texts), len(r.out.dims)
    r.out.counts["copies"] = tree.count_copies(r.out.top, r.out.shared)
    return r.out


@dataclass
class Brought:
    models: list  # ids directly in the design
    groups: list
    contents: Contents

    def said(self) -> str:
        c = self.contents.counts
        rows = [(c["lines"], "line"), (c["models"], "model"), (len(self.contents.shared), "component"),
                (c["texts"], "text label"), (c["dimensions"], "dimension")]
        return ", ".join(f"{n:,} {w}{'' if n == 1 else 's'}" for n, w in rows if n)


def bring_in(prj, drawing, layers=None, unit_scale: float | None = None, contents: Contents | None = None) -> Brought:
    """Everything as drawn into the project (one undo step). In an empty design a drawing in real-world coordinates
    is moved near the origin and the offset kept, as Project.import_dxf does."""
    from . import dimensions as dims
    from . import geodetect

    scale = float(unit_scale or drawing.unit_scale or 1.0)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("The unit scale must be more than 0.")
    c = contents if contents is not None else collect(drawing, layers, scale)
    if not c:
        left = c.said()
        raise ValueError(f"{Path(drawing.path).name} has nothing to bring in on the chosen layers"
                         + (f" (left out: {left})." if left else "."))
    empty = not prj.buildings and not prj.models and prj.data is None
    prj.checkpoint()
    if empty:
        lo, hi = c.bounds()
        mid = (lo + hi) / 2
        far = max(abs(mid[0]), abs(mid[1])) > 1000
        prj.offset = np.array([round(mid[0]), round(mid[1]), 0.0]) if far else np.zeros(3)
    off = np.asarray(prj.offset, float)[:3]
    tree.put_layers(prj, c.layers)
    names = tree.layer_names(prj, [row[0] for row in c.layers])
    for level in [c.top, *(s.level for s in c.shared.values())]:
        for it in level.items:
            it.layer = names.get(it.layer, it.layer)
            it.source = drawing.path
    place = np.eye(4)
    place[:3, 3] = -off
    mids, gids = tree.put(prj, c.top, c.shared, place)
    for text, p in c.texts:
        prj.annotations.append({"text": text, "point": [float(v) for v in p - off]})
    for a, b, o, text in c.dims:
        prj.dimensions.append(dims.make_dimension(a - off, b - off, o, None, text))
    geodetect.place_drawing(prj, drawing.path)
    return Brought(mids, gids, c)
