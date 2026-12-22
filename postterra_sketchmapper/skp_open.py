"""Read SketchUp files (.skp) of any version without Trimble's SDK, through OpenSKP.

OpenSKP (vendored in third_party/openskp, MIT) parses the file: SketchUp 2013-2020 files as well as 2021+ ones, into
vertices, edges, faces with holes, groups and components with their placement, materials and textures. SketchMapper
then triangulates the faces itself, with skp_native's mesher (simple convex faces as fans, faces with holes or dents
cut inside their outline), not with OpenSKP's own triangulation. Each group or component definition is triangulated
once, in its own inches, and every visible copy of it is placed; hidden faces and hidden copies are left out, and so
is a component placed inside itself (only a damaged file has one). Models come in metres, Z up, one part per material.
When OpenSKP can read only part of an older file, what it read comes in, a warning is logged and the model's note
says how many items are missing (the import shows it). A file whose copies, nested inside each other, come to more
than OpenSKP's own cap (MAX_PLACEMENTS) is refused before any is placed: a crafted one would otherwise never end.

Materials: a face takes its front material, else the paint of the group or component it sits in (passed down to the
copies inside it), else its back material, else none (the grey "Default" part). A textured material keeps its image
(as Pillow opens it) and every triangle corner its u/v, as SketchUp maps it: in the face's plane, through the face's
own texture position (pins) on the side whose material was taken, divided by the texture's tile size in inches. An
image Pillow can't decode comes in as the material's colour.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path

import numpy as np

from .skp_native import DEFAULT_COLOUR, INCH, _Mesher, _outward
from .third_party.openskp import _core
from .third_party.openskp._face_groups import compute_face_uv, face_uv_basis
from .third_party.openskp.errors import SkpParseError
from .third_party.openskp.model import SkpFile

log = logging.getLogger(__name__)
MAX_DEPTH = 64  # groups and components inside each other, as skp_native and the SDK reader
# copies placed in all (OpenSKP's own cap): a crafted file can nest copies so their number doubles at every level
MAX_PLACEMENTS = _core.MAX_EXPANDED_INSTANCES


class SkpOpenError(RuntimeError):
    """OpenSKP couldn't follow the file (the message is the reason, short)."""


def _reason(e: BaseException) -> str:
    """One short line saying why OpenSKP stopped."""
    text = str(e.args[0]) if isinstance(e, SkpParseError) and e.args else str(e)  # without the record position
    text = " ".join(text.split()) or type(e).__name__
    return text if len(text) <= 200 else text[:199] + "…"


def _image(data: bytes) -> np.ndarray | None:
    """(H, W, 4) uint8 RGBA of a texture's image bytes, as Pillow opens it; None when Pillow can't decode it."""
    from PIL import Image

    from .loaders import lowest_row_first

    try:
        with Image.open(io.BytesIO(data)) as im:
            return lowest_row_first(np.asarray(im.convert("RGBA"), dtype=np.uint8))
    except MemoryError:
        raise
    except Exception:  # not an image, a damaged one or a kind Pillow doesn't read
        return None


def _matrix(m13) -> np.ndarray:
    """4x4 of an OpenSKP placement (13 values: 3x3 by rows, translation, scale), its scale folded in."""
    if not m13 or len(m13) < 12:  # no placement: where it is, as _core.transform_point
        return np.eye(4)
    f = _core._fold_scale(list(m13))
    return np.array([[f[0], f[1], f[2], f[9]],
                     [f[3], f[4], f[5], f[10]],
                     [f[6], f[7], f[8], f[11]],
                     [0.0, 0.0, 0.0, 1.0]], float)


class _Geometry:
    """One definition's corners and edges the way skp_native._Mesher reads them."""

    __slots__ = ("xyz", "edges")

    def __init__(self, definition):
        rows = {vid: i for i, vid in enumerate(definition.vertices)}
        self.xyz = [(v.x, v.y, v.z) for v in definition.vertices.values()]
        self.edges = {eid: (rows[e.v1_id], rows[e.v2_id]) for eid, e in definition.edges.items()
                      if e.v1_id in rows and e.v2_id in rows}


def _unit(v) -> np.ndarray | None:
    v = np.asarray(v, float)
    size = float(np.linalg.norm(v)) if v.shape == (3,) else 0.0
    return v / size if size > 1e-12 and np.isfinite(size) else None


class _Triangles:
    """A definition's visible faces as triangles, in its own inches, each triangle knowing its face."""

    def __init__(self, definition):
        geo = _Geometry(definition)
        self.faces, normals, todo = [], [], []
        for face in definition.faces.values():
            if face.hidden or not face.loops:
                continue
            loops = [[(eid, orientation == -1) for eid, orientation in loop] for loop in face.loops]
            rings = [_ring(geo, loop) for loop in loops]
            # a loop that can't be followed (an edge or corner the file lost, under 3 corners) leaves the whole face
            # out: without its hole, a face would be filled over the hole
            if any(r is None or len(r) < 3 for r in rings):
                continue
            n = _unit(face.normal) if face.normal is not None else None
            if n is None:
                n = _unit(_newell(geo, rings[0]))
            if n is None:  # no normal and no area
                continue
            todo.append((len(self.faces), n, loops))
            self.faces.append(face)
            normals.append(n)
        mesher = _Mesher(geo)
        tris, face_of, tri_normals = mesher.triangles(todo)  # the face index rides in the material slot
        mesher.finish()
        self.xyz = mesher.xyz
        self.tris = _outward(self.xyz, tris, tri_normals)
        self.face_of = face_of
        self.normals = normals


def _ring(geo, loop):
    """The rows of a loop's corners, from its (edge id, reversed) uses; None when it names an edge not known."""
    rows = []
    for eid, reversed_ in loop:
        e = geo.edges.get(eid)
        if e is None:
            return None
        rows.append(e[1] if reversed_ else e[0])
    return rows


def _newell(geo, rows):
    """The Newell normal (area vector) of a ring of corner rows."""
    p = np.asarray([geo.xyz[r] for r in rows], float)
    return np.cross(p, np.roll(p, -1, axis=0)).sum(axis=0) / 2.0


class _Assembler:
    def __init__(self, model):
        self.model = model
        self.by_id = model.materials_by_id
        self.triangles = {}  # id(definition) -> _Triangles
        self.groups = {}  # (id(definition), id(paint)) -> {material key: (corners, triangles, uv | None)}
        self.materials = {}  # material key -> Material (None: unpainted)
        self.images = {}  # material key -> image | None
        self.out = {}  # material key -> [(corners in the model's inches, triangles, uv | None)]

    # ------------------------------------------------------------------ materials
    def material(self, mid):
        return self.by_id.get(mid) if mid is not None else None

    def image(self, key):
        """The decoded texture of a material, or None when it has none or it can't be decoded."""
        if key not in self.images:
            mat = self.materials[key]
            tex = mat.texture if mat is not None else None
            self.images[key] = _image(tex.data) if tex is not None and tex.data else None
        return self.images[key]

    def choose(self, face, paint):
        """(material, uv transform) of a face inside a copy painted *paint*."""
        front = self.material(face.material_id)
        if front is not None:
            return front, face.uv_transform
        if paint is not None:  # the paint shows on the front side, so the front's texture position (as OpenSKP)
            return paint, face.uv_transform
        back = self.material(face.back_material_id)
        if back is not None:
            return back, face.uv_transform_back
        return None, None

    # ------------------------------------------------------------------ one definition, one paint
    def groups_of(self, definition, paint):
        gkey = (id(definition), id(paint))
        if gkey in self.groups:
            return self.groups[gkey]
        t = self.triangles.get(id(definition))
        if t is None:
            t = self.triangles[id(definition)] = _Triangles(definition)
        keys, uvts = [], []
        for face in t.faces:
            mat, uvt = self.choose(face, paint)
            key = id(mat) if mat is not None else None
            self.materials.setdefault(key, mat)
            keys.append(key)
            uvts.append(uvt)
        g = {}
        if len(t.tris):
            slot = {k: i for i, k in enumerate(dict.fromkeys(keys))}
            tri_slot = np.asarray([slot[k] for k in keys], np.int64)[t.face_of]
            for key, i in slot.items():
                pick = np.flatnonzero(tri_slot == i)
                if not len(pick):
                    continue
                tris = t.tris[pick]
                if self.image(key) is not None:
                    g[key] = self.textured(t, tris, t.face_of[pick], uvts, self.materials[key].texture)
                else:
                    rows, inv = np.unique(tris, return_inverse=True)
                    g[key] = (t.xyz[rows], inv.reshape(-1, 3), None)
        self.groups[gkey] = g
        return g

    @staticmethod
    def textured(t, tris, faces, uvts, texture):
        """Every triangle its own three corners, each with its u/v (as OpenSKP maps a texture)."""
        tile_w = texture.width if texture.width and texture.width > 1e-9 else 1.0
        tile_h = texture.height if texture.height and texture.height > 1e-9 else 1.0
        corners = t.xyz[tris.reshape(-1)]
        points = corners.tolist()
        bases, uv = {}, []
        for j, f in enumerate(faces.tolist()):
            if f not in bases:
                bases[f] = face_uv_basis(tuple(float(c) for c in t.normals[f]))
            xr, yr = bases[f]
            uv.extend(compute_face_uv(p, xr, yr, uvts[f], tile_w, tile_h) for p in points[3 * j:3 * j + 3])
        return corners, np.arange(len(corners), dtype=np.int64).reshape(-1, 3), np.asarray(uv, float).reshape(-1, 2)

    # ------------------------------------------------------------------ the walk
    def count(self, definition, depth=0, path=frozenset(), seen=None) -> int:
        """How many copies place() would place from *definition* down, counted without placing them: each
        definition once per depth it sits at, so 2 ** 60 copies from 60 records take 60 steps."""
        if depth > MAX_DEPTH:
            return 0
        seen = {} if seen is None else seen
        key = (id(definition), depth)
        if key not in seen:
            path = path | {id(definition)}
            seen[key] = 1 + sum(self.count(child, depth + 1, path, seen) for _i, child in self.copies(definition, path))
        return seen[key]

    def copies(self, definition, path):
        """(instance, its definition) of the visible copies inside *definition*; a copy of a definition in *path*
        (a component inside itself: only a damaged file has one) is left out, it would never end."""
        for inst in definition.instances:
            child = self.model.definitions.get(inst.ref_idx)
            if not inst.hidden and child is not None and id(child) not in path:
                yield inst, child

    def place(self, definition, matrix, paint, depth, path=frozenset()):
        """Place a definition and, inside it, its visible copies of others. *path*: the definitions it sits in."""
        if depth > MAX_DEPTH:
            return
        mirrored = np.linalg.det(matrix[:3, :3]) < 0
        for key, (corners, tris, uv) in self.groups_of(definition, paint).items():
            pts = corners @ matrix[:3, :3].T + matrix[:3, 3]
            self.out.setdefault(key, []).append((pts, tris[:, ::-1] if mirrored else tris, uv))
        path = path | {id(definition)}
        for inst, child in self.copies(definition, path):
            own = self.material(inst.material_id)
            self.place(child, matrix @ _matrix(inst.matrix), own if own is not None else paint, depth + 1, path)

    def parts(self):
        from .loaders import MeshPart

        parts = []
        self.triangles.clear()
        self.groups.clear()
        for key in list(self.out):
            pieces = self.out.pop(key)
            verts, faces, uvs, base = [], [], [], 0
            for pts, tris, uv in pieces:
                verts.append(pts)
                faces.append(tris + base)
                uvs.append(uv)
                base += len(pts)
            mat = self.materials[key]
            image = self.image(key)
            name = mat.name if mat is not None else "Default"
            colour = tuple(int(c) for c in mat.color[:3]) if mat is not None else DEFAULT_COLOUR
            parts.append(MeshPart(vertices=np.vstack(verts) * INCH, faces=np.vstack(faces).astype(np.int64),
                                  uv=np.vstack(uvs) if image is not None else None, image=image, color=colour,
                                  name=name))
        return [p for p in parts if len(p.faces)]


def load(path):
    """A .skp file of any SketchUp version as a MeshModel (metres, Z up), read with OpenSKP.

    Raises SkpOpenError when OpenSKP can't follow the file, could read only part of it and that part has no faces, or
    the file places more than MAX_PLACEMENTS copies (counted before any is placed); ValueError when the whole file was
    read and nothing in it is visible. When OpenSKP could read only part of the file, what it read opens, a warning is
    logged and the model's note says how many items are missing."""
    from .loaders import MeshModel, _recentre_offset

    try:
        model = SkpFile.open(path).parse()
    except MemoryError:
        raise
    except Exception as e:
        raise SkpOpenError(_reason(e)) from e
    n = model.unread_root_entities
    note = f"{n} item{'s' if n != 1 else ''} of the file could not be read" if n > 0 else ""
    if n > 0:
        log.warning("%s: %s and %s left out.", Path(path).name, note, "were" if n != 1 else "was")
    work = _Assembler(model)
    if work.count(model.root) > MAX_PLACEMENTS:
        raise SkpOpenError(f"it places groups and components inside each other more than {MAX_PLACEMENTS:,} times")
    work.place(model.root, np.eye(4), None, 0)
    model = work.model = None  # every face is a triangle now: the file's own objects go before the parts are made
    parts = work.parts()
    if not parts:
        if n > 0:  # part of the file could not be read: the visible part may be in what was lost, not "no surfaces"
            raise SkpOpenError("only part of the file could be read, and that part has no faces")
        raise ValueError(f"No faces found in {Path(path).name}")
    off = _recentre_offset(np.vstack([p.vertices for p in parts]))
    for p in parts:
        p.vertices = p.vertices - off
    return MeshModel(parts=parts, offset=off, source=str(path), note=note)


def load_any(path):
    """A .skp file as a MeshModel, trying the readers in turn: skp_native (2021+ files), then OpenSKP (any version),
    then Trimble's SDK, only when it is set up and both built-in readers could not follow the file.

    A 2021+ file with textured materials (skp_native.has_textures) goes to OpenSKP first, as skp_native reads colours
    only. When OpenSKP can't read all of it (an error, only part of the file, not enough memory, no faces), skp_native
    reads the whole file and the model's note says its textures came in as plain colours; OpenSKP is not tried again.
    Only when skp_native fails too does what OpenSKP read in part come in (or its "No faces found" is raised).

    Whatever stops skp_native (its own SkpFormatError, or a damaged archive: BadZipFile, zlib.error, OSError ...) goes
    on to OpenSKP, and then the SDK. Only MemoryError and skp_native's "No faces found" ValueError (the file really has
    nothing visible) pass straight up; so does OpenSKP's ValueError. When every reader fails, raises
    skp.SketchUpUnavailable saying so in plain words."""
    from . import skp, skp_native

    name = Path(path).name
    reason = ""
    native = skp_native.can_read(path)
    tried = False  # OpenSKP has read this file already (a textured 2021+ one): not again
    part = None  # what OpenSKP read of it, when it could read only part of it
    no_faces = None  # OpenSKP found nothing visible in it: raised if skp_native can't read it either
    left_out = ""  # why its textures come in as plain colours
    if native and skp_native.has_textures(path):
        tried = True
        try:
            model = load(path)
        except MemoryError:
            left_out = "not enough memory to read them"
        except SkpOpenError as e:
            reason, left_out = str(e), "their reader could not follow this file"
        except ValueError as e:
            no_faces, left_out = e, "their reader found no faces"
        else:
            if not model.note:
                return model
            part, left_out = model, "their reader could read only part of this file"
        log.warning("%s: textures left out (%s); reading it again with skp_native.", name, reason or left_out)
    if native:
        try:
            model = skp_native.load(path)
        except MemoryError:
            raise
        except ValueError as e:
            if str(e).startswith("No faces found"):
                raise
            reason = reason or _reason(e)
        except Exception as e:  # SkpFormatError, or a damaged archive
            reason = reason or _reason(e)
        else:
            if left_out:
                model.note = "; ".join(t for t in (model.note, f"textures came in as plain colours: {left_out}") if t)
            return model
    if part is not None:
        return part
    if no_faces is not None:
        raise no_faces
    if not tried:
        try:
            return load(path)
        except SkpOpenError as e:
            reason = str(e)
    sdk = "Trimble's SketchUp C SDK can try it too (optional: ☰ File → SketchUp files…)."
    if skp.find_dll() is not None:
        try:
            return skp._load_with_sdk(path)
        except (skp.SketchUpUnavailable, skp.SketchUpError):
            sdk = "Trimble's SketchUp C SDK could not open it either."
    raise skp.SketchUpUnavailable(
        f"SketchMapper could not open {name} ({reason}). The file may be damaged, or saved by a SketchUp this reader "
        f"doesn't know yet. {sdk}")
