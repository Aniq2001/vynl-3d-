"""A SketchUp file with its groups, components, tags, scenes, texts and dimensions (no Qt, no SDK).

skp_open.py opens a .skp file as one model; this keeps what is in it apart, as far as OpenSKP can read it:

* a component becomes a component, its copies share one definition, also inside each other; a group becomes a group;
* tags keep their colour and whether they are on. Things on no tag inside a copy take the copy's tag, and everything in
  a copy whose tag is off is off too, as it is drawn there;
* scenes become scenes with their camera and the tags they hide;
* single edges become free lines, linear dimensions and text labels come along;
* hidden things are left out, and counted.

Past MAX_COPIES groups and copies, the deepest ones are joined into what they are in. Faces are triangulated and
textured by skp_open's own code, so both imports look the same."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import structured_in as tree
from .skp_native import DEFAULT_COLOUR, INCH
from .skp_open import MAX_PLACEMENTS, SkpOpenError, _Assembler, _matrix, _reason, _Triangles
from .third_party.openskp.model import SkpFile

MAX_COPIES = 2_000
MAX_LABELS = 500
LINE_COLOUR = (40, 40, 40)
UNTAGGED = {"", "layer0", "untagged"}


@dataclass
class Contents:
    """What a file holds, in metres and in its own coordinates."""

    name: str
    top: tree.Level = field(default_factory=tree.Level)
    shared: dict = field(default_factory=dict)
    layers: list = field(default_factory=list)  # (name, colour, visible)
    texts: list = field(default_factory=list)  # (text, point, where its arrow points or None)
    dims: list = field(default_factory=list)  # (a, b, offset, text)
    scenes: list = field(default_factory=list)  # (name, camera, names of the tags it hides)
    left_out: Counter = field(default_factory=Counter)
    joined: bool = False  # the deepest groups were joined

    def said(self) -> str:
        return tree.counted(self.left_out)


class _Reader(_Assembler):
    def __init__(self, model, names: dict, title: str):
        super().__init__(model)
        self.names = names  # id of a tag -> its name
        self.out_ = Contents(title)
        self.tags = {self.tag_name(lay.name): lay for lay in model.layers}
        self.flags = {}  # id(definition) -> (something on no tag, something unpainted)
        self.pieces_of = {}  # (id(definition), id(paint)) -> {(tag, material key): (corners, triangles, uv)}
        self.edges_of = {}
        self.keys = {}
        self.folders = {}
        self.depth_limit = 0

    # ------------------------------------------------------------------ tags
    @staticmethod
    def tag_name(name) -> str:
        return "0" if str(name or "").strip().lower() in UNTAGGED else str(name)

    def tag_of(self, entity) -> str:
        lay = getattr(entity, "layer", None)
        return self.tag_name(self.names.get(lay, "") if isinstance(lay, int) else lay)

    def is_off(self, tag) -> bool:
        lay = self.tags.get(tag)
        return lay is not None and lay.hidden

    def shown_on(self, own: str, around: str) -> str:
        """The tag a thing on *own* is on inside a copy that is on *around*."""
        return around if own == "0" or self.is_off(around) else own

    def definition_flags(self, d, path=frozenset()) -> tuple:
        if id(d) in self.flags:
            return self.flags[id(d)]
        bare = any(self.tag_of(x) == "0" for x in (*d.faces.values(), *d.edges.values()))
        plain = any(f.material_id is None for f in d.faces.values())
        path = path | {id(d)}
        for inst in d.instances:
            child = self.model.definitions.get(inst.ref_idx)
            if child is None or id(child) in path:
                continue
            b, p = self.definition_flags(child, path)
            bare |= b and self.tag_of(inst) == "0"
            plain |= p and self.material(inst.material_id) is None
        self.flags[id(d)] = (bare, plain)
        return self.flags[id(d)]

    # ------------------------------------------------------------------ what is directly in a definition
    def pieces(self, definition, paint) -> dict:
        """skp_open's groups_of, with the tags kept apart."""
        key = (id(definition), id(paint))
        if key in self.pieces_of:
            return self.pieces_of[key]
        t = self.triangles.get(id(definition))
        if t is None:
            t = self.triangles[id(definition)] = _Triangles(definition)
        slots, uvts = [], []
        for face in t.faces:
            mat, uvt = self.choose(face, paint)
            mkey = id(mat) if mat is not None else None
            self.materials.setdefault(mkey, mat)
            slots.append((self.tag_of(face), mkey))
            uvts.append(uvt)
        out = {}
        if len(t.tris):
            at = {k: i for i, k in enumerate(dict.fromkeys(slots))}
            which = np.asarray([at[k] for k in slots], np.int64)[t.face_of]
            for (tag, mkey), i in at.items():
                pick = np.flatnonzero(which == i)
                if not len(pick):
                    continue
                tris = t.tris[pick]
                if self.image(mkey) is not None:
                    out[tag, mkey] = self.textured(t, tris, t.face_of[pick], uvts, self.materials[mkey].texture)
                else:
                    rows, inv = np.unique(tris, return_inverse=True)
                    out[tag, mkey] = (t.xyz[rows], inv.reshape(-1, 3), None)
        self.pieces_of[key] = out
        return out

    def loose_edges(self, definition) -> dict:
        """{tag: [(points, closed)]} of the edges no face uses, joined end to end."""
        if id(definition) in self.edges_of:
            return self.edges_of[id(definition)]
        used = {eid for f in definition.faces.values() for loop in f.loops for eid, _o in loop}
        by_tag: dict = {}
        for eid, e in definition.edges.items():
            if eid not in used and not e.hidden and e.v1_id != e.v2_id and e.v1_id in definition.vertices \
                    and e.v2_id in definition.vertices:
                by_tag.setdefault(self.tag_of(e), []).append((e.v1_id, e.v2_id))
        spot = {i: (v.x, v.y, v.z) for i, v in definition.vertices.items()}
        out = {tag: [([spot[i] for i in ids], closed) for ids, closed in _chains(pairs)]
               for tag, pairs in by_tag.items()}
        self.edges_of[id(definition)] = out
        return out

    # ------------------------------------------------------------------ levels
    def hidden_copies(self, definition):
        self.out_.left_out["hidden groups and components"] += sum(
            1 for i in definition.instances if i.hidden and i.ref_idx in self.model.definitions)
        self.out_.left_out["hidden faces"] += sum(1 for f in definition.faces.values() if f.hidden)

    def level(self, definition, paint, around, depth, path, name) -> tree.Level:
        """The definition's things; copies deeper than the limit are joined into them."""
        got, lines = {}, {}

        def gather(d, matrix, paint_, around_, deep, path_):
            mirrored = matrix is not None and np.linalg.det(matrix[:3, :3]) < 0

            def at(p):
                p = np.asarray(p, float)
                return p if matrix is None else p @ matrix[:3, :3].T + matrix[:3, 3]

            for (tag, mkey), (corners, tris, uv) in self.pieces(d, paint_).items():
                got.setdefault((self.shown_on(tag, around_), mkey), []).append(
                    (at(corners), tris[:, ::-1] if mirrored else tris, uv))
            for tag, runs in self.loose_edges(d).items():
                lines.setdefault(self.shown_on(tag, around_), []).extend((at(p), c) for p, c in runs)
            if deep:
                path_ = path_ | {id(d)}
                for inst, child in self.copies(d, path_):
                    own = self.material(inst.material_id)
                    m = _matrix(inst.matrix)
                    gather(child, m if matrix is None else matrix @ m, own if own is not None else paint_,
                           self.shown_on(self.tag_of(inst), around_), True, path_)

        join = depth >= self.depth_limit
        gather(definition, None, paint, around, join, path)
        level = tree.Level()
        self.things(level, got, lines, name)
        if join:
            return level
        path = path | {id(definition)}
        for inst, child in self.copies(definition, path):
            own = self.material(inst.material_id)
            paint_ = own if own is not None else paint
            tag = self.shown_on(self.tag_of(inst), around)
            m = _matrix(inst.matrix)
            m[:3, 3] *= INCH
            if abs(np.linalg.det(m[:3, :3])) < 1e-12 or not np.isfinite(m).all():
                self.out_.left_out["copies without a size"] += 1
                continue
            bare, plain = self.definition_flags(child)
            key = (id(child), id(paint_) if plain else None, tag if bare or self.is_off(tag) else None,
                   depth + 1 if self.out_.joined else None)  # at another depth other things are joined
            if child.is_group or inst.is_group:
                if key not in self.folders:  # copies of a group have the same things in them
                    self.folders[key] = self.level(child, paint_, tag, depth + 1, path, inst.name or child.name)
                if self.folders[key]:
                    level.folders.append((inst.name or "Group", m, self.folders[key]))
                continue
            if key not in self.keys:
                self.keys[key] = None
                inside = self.level(child, paint_, tag, depth + 1, path, child.name)
                if inside:
                    self.keys[key] = f"{len(self.out_.shared)}"
                    self.out_.shared[self.keys[key]] = tree.Shared(
                        child.name.strip() or "Component", inside, child.description or "",
                        bool(child.always_faces_camera), bool(child.shadows_face_sun))
            if self.keys[key] is not None:
                level.copies.append((self.keys[key], inst.name or "", m))
        return level

    def things(self, level, got, lines, name):
        from .lines3d import clean_run, line_parts
        from .loaders import MeshPart

        by_tag: dict = {}
        for (tag, mkey), pieces in got.items():
            V, F, U, base = [], [], [], 0
            for pts, tris, uv in pieces:
                V.append(pts)
                F.append(tris + base)
                U.append(uv)
                base += len(pts)
            mat, image = self.materials[mkey], self.image(mkey)
            by_tag.setdefault(tag, []).append(MeshPart(
                vertices=np.vstack(V) * INCH, faces=np.vstack(F).astype(np.int64),
                uv=np.vstack(U) if image is not None else None, image=image,
                color=tuple(int(c) for c in mat.color[:3]) if mat is not None else DEFAULT_COLOUR,
                name=mat.name if mat is not None else "Default"))
        title = name.strip() or "Model"
        for tag, parts in by_tag.items():
            level.items.append(tree.make_item(title if tag == "0" or len(by_tag) == 1 else f"{title} {tag}", parts,
                                              tag))
        for tag, runs in lines.items():
            good = []
            for pts, closed in runs:
                try:
                    good.append(clean_run(np.asarray(pts, float) * INCH, closed))
                except ValueError:
                    continue
            if good:
                level.items.append(tree.make_item(f"{title} lines", line_parts(good, LINE_COLOUR), tag))

    # ------------------------------------------------------------------ texts, dimensions and scenes
    def labels(self, d, matrix, around, path):
        out = self.out_

        def at(p):
            return (matrix[:3, :3] @ np.asarray(p, float) + matrix[:3, 3]) * INCH

        for t in d.texts:
            text = " ".join(str(t.text).split())
            if not text:
                continue
            if t.hidden or self.is_off(self.shown_on(self.tag_of(t), around)):
                out.left_out["hidden texts and dimensions"] += 1
            elif t.leader_type == 0 or t.point is None:
                out.left_out["texts fixed to the screen"] += 1
            elif len(out.texts) >= MAX_LABELS:
                out.left_out["texts past the limit"] += 1
            else:
                p = np.asarray(t.point, float)
                lead = np.asarray(t.leader if t.leader is not None else (0, 0, 0), float)
                ok = np.isfinite(p).all() and np.isfinite(lead).all()
                if ok and np.linalg.norm(lead) > 1e-6 and t.display_leader:
                    out.texts.append((text, at(p + lead), at(p)))
                elif ok:
                    out.texts.append((text, at(p), None))
        for q in d.dimensions:
            if q.hidden or self.is_off(self.shown_on(self.tag_of(q), around)):
                out.left_out["hidden texts and dimensions"] += 1
            elif q.a is None or q.b is None or len(out.dims) >= MAX_LABELS or np.allclose(q.a, q.b):
                out.left_out["dimensions"] += 1
            else:
                a, b = at(q.a), at(q.b)
                out.dims.append((a, b, at(np.asarray(q.a, float) + _dim_offset(q)) - a, str(q.text or "")))
        path = path | {id(d)}
        for inst, child in self.copies(d, path):
            if self.labelled(child, path):
                self.labels(child, matrix @ _matrix(inst.matrix), self.shown_on(self.tag_of(inst), around), path)

    def labelled(self, d, path) -> bool:
        """Is there a text or dimension in the definition, however deep?"""
        key = ("labels", id(d))
        if key not in self.flags:
            self.flags[key] = False
            self.flags[key] = bool(d.texts or d.dimensions) or any(
                self.labelled(c, path | {id(d)}) for _i, c in self.copies(d, path | {id(d)}))
        return self.flags[key]

    def read_scenes(self):
        for page in self.model.pages:
            try:
                eye, target = np.asarray(page.eye, float) * INCH, np.asarray(page.target, float) * INCH
                up = np.asarray(page.up if page.up is not None else (0, 0, 1), float)
                ok = all(v.shape == (3,) and np.isfinite(v).all() for v in (eye, target, up))
            except (TypeError, ValueError):
                ok = False
            if not ok or np.linalg.norm(eye - target) < 1e-9 or np.linalg.norm(up) < 1e-9:
                self.out_.left_out["scenes without a camera"] += 1
                continue
            half = float(page.ortho_height or 0.0) * INCH / 2
            fov = float(page.fov or 35.0)
            parallel = bool(page.parallel) and half > 0
            cam = {"position": eye, "focal_point": target, "up": up, "parallel": parallel, "parallel_scale": half
                   if half > 0 else float(np.linalg.norm(eye - target)) * np.tan(np.radians(fov / 2)),
                   "view_angle": fov if 1 <= fov <= 120 else 35.0}
            self.out_.scenes.append((str(page.name), cam, {self.tag_name(n) for n in page.hidden_layers}))

    # ------------------------------------------------------------------ the whole file
    def copies_to(self, limit: int) -> int:
        """Groups and copies there are when those deeper than *limit* are joined."""
        seen: dict = {}

        def count(d, depth, path):
            if depth >= limit:
                return 0
            key = (id(d), depth)
            if key not in seen:
                path = path | {id(d)}
                seen[key] = sum(1 + count(c, depth + 1, path) for _i, c in self.copies(d, path))
            return seen[key]

        return count(self.model.root, 0, frozenset())

    def read(self) -> Contents:
        root, out = self.model.root, self.out_
        if self.count(root) > MAX_PLACEMENTS:
            raise SkpOpenError(f"it places groups and components inside each other more than {MAX_PLACEMENTS:,} times")
        from .groups import MAX_DEPTH as DEEPEST

        self.depth_limit = 0
        while self.depth_limit < DEEPEST - 1:
            n = self.copies_to(self.depth_limit + 1)
            if n > MAX_COPIES:
                out.joined = True
                break
            if n == self.copies_to(self.depth_limit):
                self.depth_limit += 1
                break
            self.depth_limit += 1
        else:
            out.joined = True
        for d in (root, *self.model.definitions.values()):
            self.hidden_copies(d)
        out.top = self.level(root, None, "0", 0, frozenset(), out.name)
        self.labels(root, np.eye(4), "0", frozenset())
        self.read_scenes()
        out.layers = [(self.tag_name(lay.name), (lay.color_r, lay.color_g, lay.color_b), not lay.hidden)
                      for lay in self.model.layers if self.tag_name(lay.name) != "0"]
        if self.model.unread_root_entities > 0:
            out.left_out["things the reader could not follow"] += self.model.unread_root_entities
        return out


def _chains(pairs) -> list:
    """[(vertex ids in order, closed)]: edges joined end to end wherever just two meet."""
    at: dict = {}
    for k, (a, b) in enumerate(pairs):
        at.setdefault(a, []).append(k)
        at.setdefault(b, []).append(k)
    used, out = [False] * len(pairs), []

    def walk(k, start):
        ids = [start]
        while k is not None:
            used[k] = True
            a, b = pairs[k]
            ids.append(b if ids[-1] == a else a)
            rest = at[ids[-1]]
            k = next((j for j in rest if not used[j]), None) if len(rest) == 2 else None
        return ids

    for v, ks in at.items():  # from every end and every crossing first, then the rings that are left
        if len(ks) != 2:
            for k in ks:
                if not used[k]:
                    ids = walk(k, v)
                    out.append((ids, False))
    for k, (a, _b) in enumerate(pairs):
        if not used[k]:
            ids = walk(k, a)
            out.append((ids[:-1], True) if ids[0] == ids[-1] and len(ids) > 3 else (ids, False))
    return out


def _dim_offset(q) -> np.ndarray:
    """From the measured points to the dimension's line, in the file's inches."""
    if q.offset_vector is not None:
        return np.asarray(q.offset_vector, float)
    ab = np.asarray(q.b, float) - np.asarray(q.a, float)
    ab /= np.linalg.norm(ab)
    for n in (q.normal, q.plane_x):  # newer files have the two the other way round (see openskp's Dimension)
        if n is not None and abs(float(np.dot(n, ab))) < 1e-3 and np.linalg.norm(n) > 0.5:
            return np.cross(np.asarray(n, float), ab) * float(q.offset or 0.0)
    return np.zeros(3)


def read(path) -> Contents:
    """The file's contents; changes nothing. SkpOpenError when the reader can't follow the file."""
    try:
        f = SkpFile.open(path)
        model = f.parse()
    except MemoryError:
        raise
    except Exception as e:
        raise SkpOpenError(_reason(e)) from e
    names = (f._parsed or {}).get("layer_id_to_name") or {}
    return _Reader(model, names, Path(path).stem).read()


@dataclass
class Brought:
    models: list
    groups: list
    contents: Contents

    def said(self) -> str:
        c = self.contents
        rows = [(len(self.models), "model"), (len(self.groups), "group or copy"),
                (len(c.shared), "component"), (len(c.layers), "tag"), (len(c.scenes), "scene"),
                (len(c.texts), "text"), (len(c.dims), "dimension")]
        plural = {"group or copy": "groups and copies"}
        return ", ".join(f"{n:,} {w if n == 1 else plural.get(w, w + 's')}" for n, w in rows if n)


def bring_in(prj, path, contents: Contents | None = None) -> Brought:
    """The file into the project as it is made up (one undo step). In an empty design it keeps its own coordinates
    (moved near the origin when it is far away); else it stands 2 m beside what is there, as other models do."""
    from . import dimensions as dims
    from .project import MODEL_GAP

    c = contents if contents is not None else read(path)
    b = tree.bounds(c.top, c.shared)
    if b is None:
        left = c.said()
        raise ValueError(f"No faces or lines found in {Path(path).name}" + (f" (left out: {left})." if left else "."))
    lo, hi = b
    empty = not prj.buildings and not prj.models and prj.data is None
    mid = (lo + hi) / 2
    move = np.zeros(3)
    if empty:
        if np.abs(mid[:2]).max() > 1000:
            move[:2] = -np.round(mid[:2])
    else:
        there = prj.scene_bounds()
        if there is not None:
            move = np.array([there[1][0] + MODEL_GAP - lo[0], (there[0][1] + there[1][1]) / 2 - mid[1], 0.0])
    prj.checkpoint()
    tree.put_layers(prj, c.layers)
    names = tree.layer_names(prj, [row[0] for row in c.layers])
    for level in _levels(c):
        for it in level.items:
            it.layer = names.get(it.layer, it.layer)
            it.source = str(path)
    place = np.eye(4)
    place[:3, 3] = move
    mids, gids = tree.put(prj, c.top, c.shared, place)
    for text, p, to in c.texts:
        label = {"text": text, "point": (p + move).tolist()}
        if to is not None:
            label.update(anchor=(to + move).tolist(), leader_end=label["point"], auto_kind="note")
        prj.annotations.append(label)
    for a, e, off, text in c.dims:
        prj.dimensions.append(dims.make_dimension(a + move, e + move, off, None, text))
    for name, cam, hidden in c.scenes:
        cam = {**cam, "position": (cam["position"] + move).tolist(), "up": cam["up"].tolist(),
               "focal_point": (cam["focal_point"] + move).tolist()}
        hidden = {names.get(n, n) for n in hidden}
        prj.add_scene(cam, name, tags={lay.name: lay.name not in hidden for lay in prj.layers},
                      include_hidden=False, include_section=False, include_style=False, include_shadows=False,
                      include_axes=False)
    return Brought(mids, gids, c)


def _levels(c: Contents):
    stack = [c.top, *(s.level for s in c.shared.values())]
    while stack:
        level = stack.pop()
        yield level
        stack += [lv for _n, _m, lv in level.folders]
