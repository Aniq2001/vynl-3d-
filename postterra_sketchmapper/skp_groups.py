"""Save the design as a .skp file as it is made up: groups, components with their copies, tags, scenes (no Qt, no SDK).

skp_save.py writes one group for every surface; this writes one group for every building and model, inside the groups
it is in, on its tag. A component is written once, with a copy wherever it stands. Tags keep their colour, and things
on a tag that is off are in the file, on a tag that is off. Free lines, stickers, dimensions, text labels and scenes
go along. Faces and pictures are written by skp_save's own code."""
from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path

import numpy as np

from . import export_nodes as en
from .skp_save import INCH, TILE, _Mesh, _png, _write, replacing


class _Names:
    """Names that are used once: "Wall", "Wall#1", "Wall#2"."""

    def __init__(self):
        self.taken = set()

    def free(self, name, other="Group") -> str:
        base = " ".join(str(name or "").split()) or other
        out, k = base, 0
        while out.lower() in self.taken:
            k += 1
            out = f"{base}#{k}"
        self.taken.add(out.lower())
        return out


class _Thing:
    """A building, model, room wall or sticker: what is written as one group."""

    def __init__(self, name, tag, pieces, runs=()):
        self.name, self.tag, self.pieces, self.runs = name, tag, pieces, runs


def _everything_on(prj):
    """A copy of the project with every tag on: the file says itself which are off."""
    out = prj.snapshot()
    for lay in out.layers:
        lay.visible = True
    return out


class _Writer:
    def __init__(self, prj, shift):
        from .third_party.openskp import create

        self.refused = create.SkpWriteError
        self.b = create.create()
        self.b.set_document_options(length_unit=4)  # metres
        self.prj, self.shift = prj, np.asarray(shift, float)
        self.names, self.material_names = _Names(), _Names()
        self.materials, self.tags, self.lost = {}, {}, 0
        self.count = Counter()
        self.made = {}  # component name -> its definition in the file, None when nothing is in it

    # ------------------------------------------------------------------ what there is
    def collect(self) -> dict:
        """{group id or None: [_Thing]}"""
        from . import lines3d

        prj = self.prj
        out: dict = {}
        stickers = [s for s in prj.stickers if s.decal is not None and len(s.decal.faces)]
        nodes = en.scene_nodes(prj)
        whose = stickers if len(stickers) == sum(n.key[0] == "sticker" for n in nodes) else None
        hidden = prj.hidden_items()[1]
        for node in nodes:
            kind, k = node.key
            gid, tag = None, "0"
            if kind in ("building", "model"):
                gid, tag = prj.owner_of(kind, k), getattr(node.item, "layer", "0")
            elif kind == "sticker" and whose is not None:
                st = whose[k - 1]
                owner = (("building", prj.building(st.building_id)) if st.building_id is not None else
                         ("model", prj.model(st.model_id)) if st.model_id is not None else None)
                if owner is not None and owner[1] is not None:
                    gid, tag = prj.owner_of(owner[0], owner[1].id), owner[1].layer
            out.setdefault(gid, []).append(_Thing(node.name, tag, node.pieces))
        for m in lines3d.line_models(prj):
            if m.id not in hidden:
                out.setdefault(prj.owner_of("model", m.id), []).append(_Thing(m.name, m.layer, [], lines3d.runs_of(m)))
        return out

    def material(self, piece) -> tuple:
        """(the material's number, does it have a picture)."""
        key = (tuple(piece.color), round(float(piece.opacity), 3),
               None if piece.image is None else (piece.image.shape, hashlib.sha1(piece.image.tobytes()).digest()))
        if key not in self.materials:
            png = _png(piece.image) if piece.image is not None and piece.uv is not None else None
            opacity = float(piece.opacity) if piece.opacity < 1.0 else None
            name = self.material_names.free(piece.name, "Colour")
            if png is not None:
                n = self.b.add_texture_material_bytes(name, png, applied_width=TILE, applied_height=TILE,
                                                      opacity=opacity)
            else:
                n = self.b.add_material(name, tuple(int(c) for c in piece.color[:3]), opacity=opacity)
            self.materials[key] = (n, png is not None)
        return self.materials[key]

    # ------------------------------------------------------------------ definitions, from the inside out
    def thing(self, t: _Thing, matrix):
        """A _Thing as a group's definition, in the axes of the group *matrix* stands for; None: nothing in it."""
        back = np.linalg.inv(matrix)
        mirrored = np.linalg.det(back[:3, :3]) < 0
        meshes = []
        for p in t.pieces:
            mat, textured = self.material_of[id(p)]
            here = en.Piece(p.name, p.vertices @ back[:3, :3].T + back[:3, 3], p.faces[:, ::-1] if mirrored
                            else p.faces, p.uv)
            mesh = _Mesh(here, np.zeros(3), textured=textured)
            if len(mesh.tris):
                meshes.append((mat, mesh))
        if not meshes and not len(t.runs):
            return None
        wrote = 0
        with self.b.add_component_definition(self.names.free(t.name), is_group=True) as d:
            for mat, mesh in meshes:
                faces, _split, lost = _write(d, mat, mesh, self.refused)
                wrote, self.lost = wrote + faces, self.lost + lost
            for pts, closed in t.runs:
                pts = (np.asarray(pts, float) @ back[:3, :3].T + back[:3, 3]) / INCH
                d.add_polyline([tuple(p) for p in pts.tolist()], closed=bool(closed))
        self.count["things"] += 1
        return d

    def inside(self, gid, matrix) -> list:
        """[(is it a component, definition, name, matrix from here, tag)] of what is directly in group *gid*."""
        rows = []
        for t in self.things.get(gid, ()):
            d = self.thing(t, matrix)
            if d is not None:
                rows.append((False, d, t.name, np.eye(4), t.tag))
        back = np.linalg.inv(matrix)
        for g in self.children.get(gid, ()):
            d = self.group(g)
            if d is not None:
                rows.append((bool(g.definition), d, g.name, back @ np.asarray(g.matrix, float), g.tag or "0"))
        return rows

    def group(self, g):
        if g.definition and g.definition in self.made:
            return self.made[g.definition]
        if g.definition and any(not st.visible for st in self.prj.storeys):  # not a copy whose storey is hidden
            g = max(self.prj.instances(g.definition), key=lambda x: sum(len(self.things.get(y.id, ()))
                                                                        for y in self.prj.subtree(x.id)))
        rows = self.inside(g.id, np.asarray(g.matrix, float))
        d = None
        if rows:
            comp = self.prj.definition(g.definition) if g.definition else None
            kw = {"is_group": True} if comp is None else {"always_faces_camera": bool(comp.face_camera),
                                                          "shadows_face_sun": bool(comp.shadows_face_sun)}
            with self.b.add_component_definition(self.names.free(g.definition or g.name), **kw) as d:
                for row in rows:
                    self.place(d, *row)
            self.count["components" if comp is not None else "groups"] += 1
        if g.definition:
            self.made[g.definition] = d
        return d

    def place(self, where, component, d, name, m, tag):
        put = where.add_instance if component else where.add_group_instance
        put(d, name=str(name or ""), translation=tuple((m[:3, 3] / INCH).tolist()),
            matrix3x3=tuple(m[:3, :3].ravel().tolist()), layer=self.tags.get(tag))
        self.count["copies"] += bool(component)

    # ------------------------------------------------------------------ the whole file
    def write(self, really_on: set) -> bytes:
        prj, b = self.prj, self.b
        self.things = self.collect()
        self.children = {}
        for g in prj.groups:
            self.children.setdefault(g.parent, []).append(g)
        self.material_of = {id(p): self.material(p) for ts in self.things.values() for t in ts for p in t.pieces}
        for lay in prj.layers:
            if lay.name != "0":
                self.tags[lay.name] = b.add_layer(lay.name, tuple(int(c) for c in lay.color[:3]),
                                                  hidden=lay.name not in really_on)
        rows = self.inside(None, np.eye(4))
        if not rows:
            raise ValueError("There is nothing to export yet: draw a building or place a model first.")
        shift = np.eye(4)
        shift[:3, 3] = self.shift
        for component, d, name, m, tag in rows:
            self.place(b, component, d, name, shift @ m, tag)

        def inches(p):
            return tuple(((np.asarray(p, float) + self.shift) / INCH).tolist())

        for q in prj.dimensions:
            off = np.asarray(q["offset"], float) / INCH
            try:
                b.add_dimension(inches(q["a"]), inches(q["b"]), offset=tuple(off.tolist())
                                if np.linalg.norm(off) > 1e-6 else 0.0, text=str(q.get("text") or ""))
                self.count["dimensions"] += 1
            except (self.refused, ValueError):
                self.count["left out"] += 1
        for a in prj.annotations:
            at = a.get("anchor") if a.get("anchor") is not None else a["point"]
            lead = (np.asarray(a["point"], float) - np.asarray(at, float)) / INCH
            b.add_text(str(a["text"]), inches(at), tuple(lead.tolist()),
                       display_leader=bool(np.linalg.norm(lead) > 1e-6))
            self.count["texts"] += 1
        for s in prj.scenes:
            cam = s.get("camera") or {}
            if not s.get("include_camera", True) or not all(cam.get(k) is not None for k in
                                                            ("position", "focal_point", "up")):
                continue
            off = [n for n, on in (s.get("tags") or {}).items() if not on] if s.get("include_tags", True) else []
            half = float(cam.get("parallel_scale") or 0.0)
            try:
                b.add_scene(str(s["name"]), inches(cam["position"]), inches(cam["focal_point"]),
                            tuple(float(v) for v in cam["up"]), perspective=not cam.get("parallel"),
                            fov=float(cam.get("view_angle") or 35.0), ortho_height=max(half, 0.01) * 2 / INCH,
                            hidden_layers=[self.tags[n] for n in off if n in self.tags])
                self.count["scenes"] += 1
            except (self.refused, ValueError):
                self.count["left out"] += 1
        return b.to_bytes()


def save(prj, path, real_coords: bool = False) -> Counter:
    """Write the project to *path*; returns how many "things", "groups", "components", "copies", ... went in. A save
    that fails leaves an old file as it was."""
    on = {lay.name for lay in prj.layers if lay.visible}
    w = _Writer(_everything_on(prj), np.asarray(prj.offset, float)[:3] if real_coords else np.zeros(3))
    data = w.write(on)
    with replacing(Path(path)) as part:
        part.write_bytes(data)
    w.count["left out"] += w.lost
    return w.count
