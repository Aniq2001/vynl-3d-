"""Writing and reading a project's textures, stickers, models and component definitions inside a zip: shared by
project files (Project.save / Project.open) and community presets (content/ in a .ptpreset).

ZipWriter writes each picture and each model's geometry once (copies share them) and gives back the JSON row
that points at the files; ZipReader turns the rows back into objects. *prefix* puts every file under a folder
("content/" in a preset). Arrays are read with allow_pickle=False: a file never runs code."""
from __future__ import annotations

import hashlib
import io
import threading
import zipfile

import numpy as np

from . import compact as compacting
from . import meshcache
from . import panel_data
from .groups import ComponentDef, content_signature
from .loaders import MeshPart, drop_back_twins
from .project import (DEFAULT_LAYER, ModelObject, Sticker, SurfaceTexture, _building_from_row, _building_row,
                      _free_name, _png_array, _png_bytes)

STORED = zipfile.ZIP_STORED  # PNG, JPEG and .npz are compressed already: deflating them again only costs time


class KeptBytes:
    """File bytes kept by a digest of what they were made from, so saving again makes them only for what changed
    (St Peter's: ~0.4 s of every save went on the same pictures and models). Least recently used go first past
    *limit* bytes. Locked: a compact copy saves on a helper thread."""

    def __init__(self, limit: int):
        self.limit, self.used, self.items, self._lock = int(limit), 0, {}, threading.Lock()

    def get(self, key, make) -> bytes:
        with self._lock:
            data = self.items.pop(key, None)
            if data is not None:
                self.items[key] = data  # now the most recently used
                return data
        data = make()
        if len(data) > self.limit:  # would push out everything else and still not fit
            return data
        with self._lock:
            if key not in self.items:
                self.items[key] = data
                self.used += len(data)
            while self.used > self.limit:
                self.used -= len(self.items.pop(next(iter(self.items))))
        return data


KEPT = KeptBytes(128 * 2**20)


def _digest(*arrays) -> bytes:
    """Of the arrays' contents, kinds and shapes: an array changed in place gets a new digest."""
    h = hashlib.blake2b(digest_size=16)
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(f"{a.dtype.str}{a.shape};".encode())
        h.update(a.data)
    return h.digest()


class ZipWriter:
    """Writes into an open zip (mode "w"). *compact*: a compact project's saving options (compact.py), or None.
    *photos*: say which ground photo a roof's picture was cut from (not in what is shared with the community)."""

    def __init__(self, z: zipfile.ZipFile, prefix: str = "", compact: dict | None = None, photos: bool = True):
        self.z, self.prefix, self.compact, self.photos = z, str(prefix), compact, photos
        self._textures = {}  # id(texture) -> file
        self._stickers = {}  # id(sticker picture) -> file
        self._geometry = {}  # model parts (by identity) -> (file, part rows)
        self._images = {}  # id(part picture) -> file
        self._pictures = {}  # digest of a picture's content -> file: copies of a design each made their own picture
        self._taken = set()  # model file names written

    def _picture(self, img, name) -> str:
        """The file holding this picture, written once for each different picture. *name(ext)*: a new file's name."""
        d = _digest(img)
        if d not in self._pictures:
            if self.compact:
                data, ext = compacting.image_bytes(img, self.compact)
            else:
                data, ext = KEPT.get(("png", d), lambda: _png_bytes(img)), ".png"
            self._pictures[d] = name(ext)
            self.z.writestr(self._pictures[d], data, compress_type=STORED)
        return self._pictures[d]

    def texture(self, t: SurfaceTexture) -> dict:
        if id(t) not in self._textures:
            stem = f"{self.prefix}images/texture_{len(self._textures)}"
            self._textures[id(t)] = self._picture(t.image, lambda ext: stem + ext)
        row = {"file": self._textures[id(t)], "tile_w": t.tile_w, "tile_h": t.tile_h, "name": t.name}
        if getattr(t, "pinned", None) is not None:  # glued to its building (map_piece.py)
            row["pinned"] = [float(v) for v in t.pinned]
        if getattr(t, "cut", None) is not None:
            row["cut"] = [float(v) for v in t.cut]
        if self.photos and getattr(t, "photo", None) is not None:
            row["photo"] = str(t.photo)
        return row

    def sticker(self, st: Sticker) -> dict:
        if id(st.image) not in self._stickers:
            self._stickers[id(st.image)] = f"{self.prefix}images/sticker_{len(self._stickers)}.png"
            self.z.writestr(self._stickers[id(st.image)], _kept_png(st.image), compress_type=STORED)
        return {"name": st.name, "file": self._stickers[id(st.image)],
                "center": np.asarray(st.center, float).tolist(),
                "normal": np.asarray(st.normal, float).tolist(), "width": st.width, "height": st.height,
                "rotation": st.rotation, "opacity": st.opacity, "two_sided": st.two_sided, "wrap": st.wrap,
                "building_id": st.building_id, "model_id": st.model_id, "backdrop": st.backdrop}

    def _orig_part(self, o, arrays: dict, i: int, mid: int) -> dict:
        """The arrays (keys ending in r<i>) and the row of part *i*'s look before it was painted."""
        k = f"r{i}"
        if self.compact:
            arrays.update(compacting.pack_part(o.vertices, o.faces, o.uv, k))
        else:
            arrays[f"v{k}"] = np.asarray(o.vertices, float)
            arrays[f"f{k}"] = np.asarray(o.faces, np.int64)
            if o.uv is not None:
                arrays[f"uv{k}"] = np.asarray(o.uv, float)
        img = None
        if o.image is not None:
            if id(o.image) not in self._images:
                stem = f"{self.prefix}models/model_{mid}_part{i}_own"
                self._images[id(o.image)] = self._picture(np.asarray(o.image, np.uint8),
                                                          lambda ext: _free_name(self._taken, stem, ext))
            img = self._images[id(o.image)]
        return {"name": o.name, "color": None if o.color is None else list(o.color), "image": img}

    def model(self, m: ModelObject) -> dict:
        key = tuple(id(p) for p in m.parts)
        if key not in self._geometry:
            fn = _free_name(self._taken, f"{self.prefix}models/model_{m.id}", ".npz")
            arrays, parts = {}, []
            for i, p in enumerate(m.parts):
                if self.compact:  # packed points and corners (compact.py), within 0.25 mm
                    arrays.update(compacting.pack_part(p.vertices, p.faces, p.uv, i))
                else:
                    arrays[f"v{i}"] = np.asarray(p.vertices, float)
                    arrays[f"f{i}"] = np.asarray(p.faces, np.int64)
                    if p.uv is not None:
                        arrays[f"uv{i}"] = np.asarray(p.uv, float)
                img = None
                if p.image is not None:
                    if id(p.image) not in self._images:
                        stem = f"{self.prefix}models/model_{m.id}_part{i}"
                        self._images[id(p.image)] = self._picture(np.asarray(p.image, np.uint8),
                                                                  lambda ext: _free_name(self._taken, stem, ext))
                    img = self._images[id(p.image)]
                row = {"name": p.name, "color": None if p.color is None else list(p.color), "image": img}
                o = getattr(p, "orig", None)
                if o is not None:  # how the part looked before it was painted: No texture brings it back
                    row["orig"] = self._orig_part(o, arrays, i, m.id)
                parts.append(row)
            self.z.writestr(fn, KEPT.get(("npz", tuple(arrays), _digest(*arrays.values())), lambda: _npz_bytes(arrays)),
                            compress_type=STORED)
            self._geometry[key] = (fn, parts)
        fn, parts = self._geometry[key]
        return {"id": m.id, "name": m.name, "layer": m.layer, "source": m.source,
                "color": None if m.color is None else list(m.color),
                "matrix": np.asarray(m.matrix, float).tolist(), "file": fn, "parts": parts,
                **({"locked": True} if m.locked else {})}

    def definition(self, d: ComponentDef) -> dict:
        c = d.content
        return {"name": d.name, "description": d.description, "glue": d.glue, "cut_opening": d.cut_opening,
                "face_camera": d.face_camera, "shadows_face_sun": d.shadows_face_sun,
                "attributes": dict(d.attributes),
                "content": {"top_buildings": list(c.get("top_buildings", [])),
                            "top_models": list(c.get("top_models", [])),
                            "buildings": [_building_row(b) for b in c.get("buildings", [])],
                            "models": [self.model(m) for m in c.get("models", [])],
                            "stickers": [self.sticker(st) for st in c.get("stickers", [])],
                            "textures": {str(bid): {k: self.texture(t) for k, t in ov.items()}
                                         for bid, ov in c.get("textures", {}).items()},
                            **({"face_textures": {str(bid): {fk: self.texture(t) for fk, t in ov.items()}
                                                  for bid, ov in c.get("face_textures", {}).items() if ov}}
                               if c.get("face_textures") else {}),
                            **({"soft": {k: dict(v) for k, v in c["soft"].items()}} if c.get("soft") else {}),
                            "groups": [dict(r, matrix=np.asarray(r["matrix"], float).tolist())
                                       for r in c.get("groups", [])]}}


def _kept_png(img) -> bytes:
    return KEPT.get(("png", _digest(img)), lambda: _png_bytes(img))


def _npz_bytes(arrays: dict) -> bytes:
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


class ZipReader:
    """Reads rows written by ZipWriter back from an open zip. A picture file is read once and shared by everything
    that uses it (textures, stickers and the models of every component)."""

    def __init__(self, z: zipfile.ZipFile):
        self.z = z
        self._pictures = {}  # file -> picture

    def _picture(self, fn: str) -> np.ndarray:
        if fn not in self._pictures:
            self._pictures[fn] = meshcache.picture(self.z.read(fn), _png_array)
        return self._pictures[fn]

    def texture(self, t: dict) -> SurfaceTexture:
        def six(key):
            v = t.get(key)
            try:
                return tuple(float(x) for x in v) if v is not None and len(v) == 6 else None
            except (TypeError, ValueError):
                return None
        return SurfaceTexture(self._picture(t["file"]), t["tile_w"], t["tile_h"], t.get("name", ""), six("pinned"),
                              six("cut"), None if t.get("photo") is None else str(t["photo"]))

    def kept_materials(self, rows) -> list:
        """The design's own material list (materials.py). Nothing is painted from it, so a damaged row is left out."""
        out = []
        for r in rows if isinstance(rows, list) else []:
            try:
                out.append(self.texture(r))
            except Exception:  # noqa: BLE001 - it must not keep the design from opening
                continue
        return out

    def sticker(self, s: dict) -> Sticker:
        return Sticker(name=s["name"], image=self._picture(s["file"]), center=np.asarray(s["center"]),
                       normal=np.asarray(s["normal"]), width=s["width"], height=s["height"],
                       rotation=s["rotation"], opacity=s["opacity"], two_sided=s.get("two_sided", False),
                       wrap=s.get("wrap", True), building_id=s.get("building_id"), model_id=s.get("model_id"),
                       backdrop=bool(s.get("backdrop", False)))

    def models(self, rows) -> list:
        """The models of *rows*; models written from shared parts share them again (within this call)."""
        arrays, models = {}, []
        for r in rows:
            fn = r["file"]
            if fn not in arrays:
                with np.load(io.BytesIO(self.z.read(fn)), allow_pickle=False) as npz:
                    data = {k: npz[k] for k in npz.files}
                parts = []
                for i, pinfo in enumerate(r.get("parts", [])):
                    img = pinfo.get("image")
                    v, f, uv = compacting.part_arrays(data, i)
                    orig = None
                    oinfo = pinfo.get("orig")
                    if oinfo is not None:  # the part's own look before it was painted
                        ov, of, ouv = compacting.part_arrays(data, f"r{i}")
                        orig = MeshPart(vertices=ov, faces=of, uv=ouv,
                                        image=self._picture(oinfo["image"]) if oinfo.get("image") else None,
                                        color=None if oinfo.get("color") is None else tuple(oinfo["color"]),
                                        name=oinfo.get("name", f"part{i}"))
                    parts.append(MeshPart(vertices=v, faces=f, uv=uv, image=self._picture(img) if img else None,
                                          color=None if pinfo.get("color") is None else tuple(pinfo["color"]),
                                          name=pinfo.get("name", f"part{i}"), orig=orig))
                arrays[fn] = drop_back_twins(parts, keep_empty=True)  # a two-sided import saved before 14 Dec
            models.append(ModelObject(id=int(r["id"]), name=str(r.get("name", "Model")), parts=list(arrays[fn]),
                                      matrix=np.asarray(r["matrix"], float), layer=str(r.get("layer", DEFAULT_LAYER)),
                                      source=str(r.get("source", "")),
                                      color=None if r.get("color") is None else tuple(r["color"]),
                                      locked=bool(r.get("locked", False))))
        return models

    def definition(self, d: dict) -> ComponentDef:
        c = d.get("content", {})
        content = {"top_buildings": [int(i) for i in c.get("top_buildings", [])],
                   "top_models": [int(i) for i in c.get("top_models", [])],
                   "buildings": [_building_from_row(b) for b in c.get("buildings", [])],
                   "models": self.models(c.get("models", [])),
                   "stickers": [self.sticker(st) for st in c.get("stickers", [])],
                   "textures": {int(bid): {k: self.texture(t) for k, t in ov.items()}
                                for bid, ov in c.get("textures", {}).items()},
                   "face_textures": {int(bid): {str(fk): self.texture(t) for fk, t in ov.items()}
                                     for bid, ov in c.get("face_textures", {}).items()},
                   "groups": [dict(r, matrix=np.asarray(r["matrix"], float)) for r in c.get("groups", [])]}
        soft = c.get("soft") if isinstance(c.get("soft"), dict) else {}
        soft = {str(k): e for k, v in soft.items() if (e := panel_data.soft_entry(v)) is not None}
        if soft:
            content["soft"] = soft  # softened edges inside it (soft_look.py)
        return ComponentDef(
            name=str(d["name"]), description=str(d.get("description", "")), glue=str(d.get("glue", "none")),
            cut_opening=bool(d.get("cut_opening", False)), face_camera=bool(d.get("face_camera", False)),
            shadows_face_sun=bool(d.get("shadows_face_sun", True)), content=content,
            attributes={str(k): str(v) for k, v in dict(d.get("attributes", {})).items()},
            signature=content_signature(content))
