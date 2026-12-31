"""The materials of a design as one list (no Qt; ui/material_tools.py shows it): what is used and where, renaming,
changing a material everywhere at once, putting one in place of another, areas, and collections in a file.

What a material is here
- On a building a face has a ``SurfaceTexture`` (a picture with its name and size, or a plain colour as a small
  one-colour picture). Faces with the same picture, name and size have the same material, also when they were painted
  one after the other.
- A part of a model has a picture or a colour but no name. It belongs to the material with the same look if there is
  one, else it is a material of its own with a name made for it.
- ``project.materials`` holds the materials kept in the design whether something uses them or not (added, loaded from
  a collection, replaced by another one). They are ``SurfaceTexture`` too and give model pictures their names; a
  width of 0 means "the size is in the model".

Nothing is changed in place: an edit puts new textures, parts and component contents in, after one checkpoint.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import weakref
import zipfile
from dataclasses import dataclass, field, replace

import numpy as np

from . import design_materials as dm
from . import mapphoto
from .project import ModelObject, SurfaceTexture

MAX_IN_FILE = 2000  # a collection file with more materials than this is refused
MAX_PICTURE_BYTES = 200_000_000  # one picture of a collection, packed
MAX_PIXELS = 100_000_000  # ... and unpacked
COLLECTION_EXT = ".ptmaterials"
MAP_NOTE = "This is the map's picture: it follows the place, so its name and picture can't be changed."

_LOOKS: dict[int, tuple] = {}  # id(picture) -> (weak reference to it, its look)


# ---------------------------------------------------------------------------------------------- what things look like
def hex_of(rgb) -> str:
    return "#%02x%02x%02x" % tuple(int(np.clip(round(float(c)), 0, 255)) for c in tuple(rgb)[:3])


def rgb_of(text) -> tuple | None:
    """(r, g, b) of a typed colour: "#a1b2c3", "a1b2c3", "#abc", "161, 178, 195", "rgb(161 178 195)"; else None."""
    s = str(text or "").strip().lower()
    m = re.fullmatch(r"#?([0-9a-f]{6})", s)
    if m:
        return tuple(int(m[1][i:i + 2], 16) for i in (0, 2, 4))
    m = re.fullmatch(r"#?([0-9a-f]{3})", s)
    if m:
        return tuple(int(c * 2, 16) for c in m[1])
    m = re.fullmatch(r"(?:rgb)?\s*\(?\s*(\d{1,3})\s*[,; ]\s*(\d{1,3})\s*[,; ]\s*(\d{1,3})\s*\)?", s)
    if m:
        rgb = tuple(int(c) for c in m.groups())
        return rgb if max(rgb) <= 255 else None
    return None


def colour_picture(rgb) -> np.ndarray:
    """The small one-colour picture a colour material is kept as (as the Materials panel makes it)."""
    return np.full((8, 8, 3), tuple(int(c) for c in tuple(rgb)[:3]), np.uint8)


def look_of(image) -> str:
    """"#rrggbb" for a picture that is one colour all over, else "pic:" and a number made from its pixels."""
    kept = _LOOKS.get(id(image))
    if kept is not None and kept[0]() is image:
        return kept[1]
    a = np.asarray(image)
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, axis=2)
    clear = a.shape[2] == 4 and not np.all(a[..., 3] == 255)  # see-through: more than a colour
    look = None
    if a.size and not clear:
        px = a[..., :3]
        if np.all(px[-1, -1] == px[0, 0]) and np.all(px[0] == px[0, 0]) and np.all(px == px[0, 0]):
            look = hex_of(px[0, 0])
    if look is None:
        rows = a if clear else a[..., :3]  # with or without a full alpha channel: the same picture
        h = hashlib.sha1(repr(rows.shape).encode())
        h.update(np.ascontiguousarray(rows))
        look = "pic:" + h.hexdigest()[:20]
    try:
        _LOOKS[id(image)] = (weakref.ref(image, lambda _r, i=id(image): _LOOKS.pop(i, None)), look)
    except TypeError:
        pass
    return look


def _tile_text(w, h) -> str:
    return f"{float(w):.4f}x{float(h):.4f}"


def key_of(tex) -> str:
    """The material a building's texture belongs to."""
    look = look_of(tex.image)
    name = str(tex.name or "").strip()
    return f"{look}|{name}" if look[0] == "#" else f"{look}|{name}|{_tile_text(tex.tile_w, tex.tile_h)}"


def default_name(look: str) -> str:
    return f"Colour {look}" if look[0] == "#" else "Picture"


# ---------------------------------------------------------------------------------------------- the list
@dataclass
class Material:
    key: str
    name: str
    look: str
    image: np.ndarray  # its picture (a small plain one for a colour)
    tile: tuple | None  # (width, height) in metres; None: the size is in the model's own coordinates
    kept: bool = False  # in project.materials
    used: bool = False
    everywhere: list = field(default_factory=list)  # "walls" / "roof" / "floor" of all buildings
    buildings: dict = field(default_factory=dict)  # building id -> its face keys
    models: dict = field(default_factory=dict)  # model id -> indices of its parts
    area: float | None = None  # square metres

    @property
    def rgb(self) -> tuple | None:
        return rgb_of(self.look) if self.look[0] == "#" else None

    @property
    def from_map(self) -> bool:
        return mapphoto.material_source(self.name) is not None

    @property
    def faces(self) -> int:
        return sum(len(v) for v in self.buildings.values()) + sum(len(v) for v in self.models.values())

    def texture(self) -> SurfaceTexture:
        w, h = self.tile or (1.0, 1.0)
        return SurfaceTexture(self.image, float(w), float(h), self.name)


def kept_of(prj) -> list:
    return list(getattr(prj, "materials", None) or [])


def _textures_of(prj):
    """Every texture on a building: (texture, where) with where (building id or None, kind or face key)."""
    for k, t in prj.textures.items():
        yield t, (None, k)
    for bid, slot in prj.building_textures.items():
        for k, t in slot.items():
            yield t, (bid, k)
    for bid, slot in prj.building_face_textures.items():
        for k, t in slot.items():
            yield t, (bid, k)
    for d in prj.definitions:
        for part in ("textures", "face_textures"):
            for slot in d.content.get(part, {}).values():
                for t in slot.values():
                    yield t, ("definition", d.name)


class _Names:
    """Which material a model part's look belongs to."""

    def __init__(self, prj):
        self.by_look: dict[str, str] = {}
        self.texture: dict[str, SurfaceTexture] = {}
        for t in kept_of(prj):
            k = key_of(t)
            self.by_look.setdefault(look_of(t.image), k)
            self.texture.setdefault(k, t)
        for t, _where in _textures_of(prj):
            k = key_of(t)
            self.by_look.setdefault(look_of(t.image), k)
            self.texture.setdefault(k, t)

    def key(self, look: str) -> str:
        return self.by_look.get(look) or f"{look}|*"


def part_look(m, p) -> str | None:
    """The look of model *m*'s part *p*; None for a part in the default colour."""
    if getattr(m, "color", None) is not None:
        return hex_of(m.color)
    if p.image is not None and p.uv is not None:
        return look_of(p.image)
    return hex_of(p.color) if p.color is not None else None


_PLAIN_PART = re.compile(r"(part|geometry|mesh|object|node|material)?[ _.-]*\d*", re.I)


def materials_in(prj, areas: bool = False) -> list:
    """Every material of the design, by name. *areas*: with the area of each (walls, roofs, floors and the surface of
    models, as Generate Report measures them)."""
    names = _Names(prj)
    out: dict[str, Material] = {}

    def of_texture(t) -> Material:
        k = key_of(t)
        if k not in out:
            look = look_of(t.image)
            tile = (float(t.tile_w), float(t.tile_h)) if t.tile_w > 0 and t.tile_h > 0 else None
            out[k] = Material(k, str(t.name or "").strip() or default_name(look), look, t.image, tile)
        return out[k]

    for t in kept_of(prj):
        of_texture(t).kept = True
    for t, (bid, k) in _textures_of(prj):
        m = of_texture(t)
        m.used = True
        if bid is None:
            m.everywhere.append(k)
    painted = {}  # building id -> whether it can have anything
    for b in prj.buildings:
        painted[b.id] = bool(prj.textures or prj.building_textures.get(b.id) or prj.building_face_textures.get(b.id))
        if painted[b.id]:
            for fk, kind, *_rest in prj._face_records(b):
                t = (prj.building_face_textures.get(b.id, {}).get(fk) or prj.building_textures.get(b.id, {}).get(kind)
                     or prj.textures.get(kind))
                if t is not None:
                    of_texture(t).buildings.setdefault(b.id, []).append(fk)

    def of_part(m, p) -> Material | None:
        look = part_look(m, p)
        if look is None:
            return None
        k = names.key(look)
        if k in out:
            return out[k]
        image = p.image if look[:4] == "pic:" else colour_picture(rgb_of(look))
        made = dm.made_here(image) if look[:4] == "pic:" else None
        name, tile = made if made is not None else (default_name(look), None)
        if made is None and look[:4] == "pic:" and not _PLAIN_PART.fullmatch((p.name or "").strip()):
            name = p.name.strip()
        out[k] = Material(k, str(name), look, image, tile)
        return out[k]

    for m in prj.models:
        for i, p in enumerate(m.parts):
            mat = of_part(m, p) if len(p.faces) else None
            if mat is not None:
                mat.used = True
                mat.models.setdefault(m.id, []).append(i)
    for d in prj.definitions:
        for m in d.content.get("models", []):
            for p in m.parts:
                mat = of_part(m, p) if len(p.faces) else None
                if mat is not None:
                    mat.used = True
    seen: dict[str, int] = {}
    for mat in out.values():  # pictures without a name of their own: told apart by a number
        n = seen[mat.name.lower()] = seen.get(mat.name.lower(), 0) + 1
        if n > 1:
            mat.name = f"{mat.name} ({n})"
    if areas:
        sums = areas_of(prj)
        for mat in out.values():
            mat.area = sums.get(mat.key, 0.0)
    return sorted(out.values(), key=lambda m: (m.name.lower(), m.key))


def material(prj, key: str) -> Material | None:
    return next((m for m in materials_in(prj) if m.key == key), None)


def find(prj, text: str) -> Material | None:
    """The material called *text* (or the only one whose name starts with it)."""
    want = str(text or "").strip().lower()
    mats = materials_in(prj)
    hit = [m for m in mats if m.name.lower() == want]
    if not hit and want:
        hit = [m for m in mats if m.name.lower().startswith(want)]
        hit = hit if len(hit) == 1 else []
    return hit[0] if hit else None


class _ByKey:
    """The design as model_report reads it, with each material's key in place of its name."""

    def __init__(self, prj):
        self.prj, self.colors = prj, prj.colors

    def component_openings(self):
        return self.prj.component_openings()

    def face_texture_at(self, bid, face_key=None):
        t = self.prj.face_texture_at(bid, face_key=face_key)
        return None if t is None else replace(t, name=key_of(t))


def areas_of(prj) -> dict:
    """{material key: square metres}: the shown sides of buildings (windows cut out) and the surface of models."""
    from . import model_report as mr

    out: dict[str, float] = {}
    proxy, openings = _ByKey(prj), prj.component_openings()
    for b in prj.buildings:
        if not (prj.textures or prj.building_textures.get(b.id) or prj.building_face_textures.get(b.id)):
            continue
        for k, e in mr.measure_building(proxy, b, openings).materials.items():
            if "|" in k:
                out[k] = out.get(k, 0.0) + e["surface"]
    names = _Names(prj)
    for m in prj.models:
        for p, world in zip(m.parts, m.world_parts()):
            look = part_look(m, p) if len(p.faces) else None
            if look is not None:
                k = names.key(look)
                out[k] = out.get(k, 0.0) + float(mr.triangle_areas(world[1], world[2]).sum())
    return out


# ---------------------------------------------------------------------------------------------- changing materials
def _free_kept(prj, tex) -> list:
    """project.materials with *tex* in it once."""
    k = key_of(tex)
    return [*[t for t in kept_of(prj) if key_of(t) != k], tex]


def add(prj, name: str, image, tile=(1.0, 1.0), checkpoint: bool = True) -> str:
    """Keep a material in the design, used or not. Returns its key."""
    image = _picture(image)
    name = str(name or "").strip() or default_name(look_of(image))
    w, h = _size(tile)
    if checkpoint:
        prj.checkpoint()
    tex = SurfaceTexture(image, w, h, name)
    prj.materials = _free_kept(prj, tex)
    return key_of(tex)


def _size(tile) -> tuple:
    try:
        w, h = (float(v) for v in tile)
    except (TypeError, ValueError):
        raise ValueError("The size must be a width and a height in metres.") from None
    if not (0.001 <= w <= 10_000 and 0.001 <= h <= 10_000):
        raise ValueError("The width and the height must be between 0.001 and 10,000 metres.")
    return w, h


def _picture(image) -> np.ndarray:
    img = np.asarray(image)
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, axis=2)
    if img.ndim != 3 or img.shape[2] not in (3, 4) or not img.size:
        raise ValueError("That is not a picture a material can be made from.")
    return img if img.dtype == np.uint8 else np.clip(img, 0, 255).astype(np.uint8)


def _swap(prj, old: Material, new: SurfaceTexture, sized: bool) -> int:
    """Everything that has *old* gets *new* (part of the caller's undo step). *sized*: new's size is a real one, not
    just "as the model has it". Returns how many faces and parts of the design changed."""
    from .groups import content_signature

    names = _Names(prj)
    on_walls = new if new.tile_w > 0 and new.tile_h > 0 else replace(new, tile_w=1.0, tile_h=1.0)
    from_photo: dict[str, SurfaceTexture] = {}  # a roof still says which ground photo it was cut from
    parts: dict[tuple, object] = {}
    new_rgb = rgb_of(look_of(new.image)) if look_of(new.image)[0] == "#" else None
    count = old.faces

    def slot_of(slot: dict) -> dict:
        out = dict(slot)
        for k, t in slot.items():
            if key_of(t) == old.key:
                p = getattr(t, "photo", None)
                out[k] = on_walls if p is None else from_photo.setdefault(p, replace(on_walls, photo=p))
        return out

    def hit(slot) -> bool:
        return any(key_of(t) == old.key for t in slot.values())

    def new_part(p, colour=None):
        key = (id(p), colour)
        if key not in parts:
            parts[key] = (p, _repainted(p, old, new, new_rgb, sized))
        return parts[key][1]

    def model_change(m):
        """(new parts, new colour) of model *m*, or None when it does not have the material."""
        if m.color is not None:
            if names.key(hex_of(m.color)) != old.key:
                return None
            if new_rgb is not None:
                return list(m.parts), new_rgb
            return [new_part(p, "all") if len(p.faces) else p for p in m.parts], None
        out = [new_part(p) if len(p.faces) and part_look(m, p) is not None
               and names.key(part_look(m, p)) == old.key else p for p in m.parts]
        return (out, None) if any(a is not b for a, b in zip(out, m.parts)) else None

    if hit(prj.textures):
        prj.textures = slot_of(prj.textures)
    for name in ("building_textures", "building_face_textures"):
        setattr(prj, name, {bid: slot_of(s) if hit(s) else s for bid, s in getattr(prj, name).items()})
    for m in prj.models:
        got = model_change(m)
        if got is not None:
            m.parts, m.color = got
    for d in prj.definitions:
        c, changed = dict(d.content), False
        for name in ("textures", "face_textures"):
            if any(hit(s) for s in c.get(name, {}).values()):
                c[name] = {bid: slot_of(s) for bid, s in c[name].items()}
                changed = True
        models = []
        for m in c.get("models", []):
            got = model_change(m)
            if got is not None:
                m = ModelObject(id=m.id, name=m.name, parts=got[0], matrix=m.matrix, layer=m.layer, source=m.source,
                                color=got[1])
                changed = True
            models.append(m)
        if changed:
            d.content = dict(c, models=models)
            d.signature = content_signature(d.content)
    return count


def _repainted(p, old: Material, new: SurfaceTexture, new_rgb, sized: bool):
    """Model part *p*, which has material *old*, with *new*."""
    if new_rgb is not None:
        return dm.painted(p, colour=new_rgb, remember=True)
    if p.image is None or p.uv is None:  # a colour so far: the picture is laid on in metres
        return dm.painted(p, new.image, (new.tile_w, new.tile_h) if sized else (1.0, 1.0), remember=True)
    uv = p.uv
    if sized and old.tile is not None:
        k = np.array([old.tile[0] / new.tile_w, old.tile[1] / new.tile_h])
        uv = uv if np.allclose(k, 1.0, atol=1e-9) else np.asarray(uv, float) * k
    elif sized:
        return dm.painted(p, new.image, (new.tile_w, new.tile_h), remember=True)
    return dm.remembered(replace(p, image=new.image, uv=uv), p)


def edit(prj, key: str, name: str | None = None, image=None, colour=None, tile=None) -> tuple:
    """Change a material everywhere it is used, in one undo step: its *name*, its picture or plain *colour*, its size
    (*tile*, metres). Returns (its new key, how many faces and parts changed)."""
    old = material(prj, key)
    if old is None:
        raise ValueError("That material is no longer in the design.")
    if old.from_map and (name is not None and name != old.name or image is not None or colour is not None):
        raise ValueError(MAP_NOTE)
    if name is not None:
        name = " ".join(str(name).split())
        if not name:
            raise ValueError("Give the material a name.")
        if mapphoto.material_source(name) is not None and not old.from_map:
            raise ValueError(f"“{name}” is the name of the map's picture. Use another name.")
        if any(m.name.lower() == name.lower() and m.key != key for m in materials_in(prj)):
            raise ValueError(f"There is already a material called “{name}”. Use another name, or Replace with…")
    img = colour_picture(colour) if colour is not None else (_picture(image) if image is not None else old.image)
    if name is None:
        name = old.name
        if colour is not None and old.name == default_name(old.look):
            name = default_name(look_of(img))  # "Colour #ffffff" that turned blue
    size = _size(tile) if tile is not None else old.tile
    new = SurfaceTexture(img, *(size or (0.0, 0.0)), name)
    if key_of(new) == old.key and img is old.image and name == old.name:
        return key, 0
    prj.checkpoint()
    n = _swap(prj, old, new, sized=size is not None)
    keep = [t for t in kept_of(prj) if key_of(t) != old.key]
    if old.kept or old.models or any(d.content.get("models") for d in prj.definitions):
        keep.append(new)  # model parts have no name: the kept material gives them this one
    prj.materials = keep
    return key_of(new), n


def resize_picture(prj, looks, tile, name: str, leave=None) -> int:
    """Every face and model part that shows the picture (*looks*: look_of it) gets the size *tile* (metres), whatever
    size it has and whatever it is called, in one undo step. A picture placed by hand on its face stays
    (SurfaceTexture.pinned; on models all that the Paint Bucket did not lay: picture_size), and so does a model that
    *leave* (model -> bool) says is a picture itself, like a photo on the ground, unless it was painted. A model has
    the size in its own axes, as new paint: one made bigger shows it bigger. *name*: what the picture is called on
    models from now on. Returns how many faces and parts changed; 0, and no undo step, when nothing shows it or all
    have that size."""
    from .groups import content_signature

    w, h = _size(tile)
    textures, parts = {}, {}  # id of what there was -> (it, what it becomes): what is shared stays shared

    def sized(t):
        if id(t) not in textures:
            look = look_of(t.image)
            stays = (look not in looks or t.pinned is not None or np.allclose((t.tile_w, t.tile_h), (w, h), rtol=1e-6)
                     or look[0] == "#" and t.name != name)  # a picture of one colour looks like that colour's paint
            textures[id(t)] = t, t if stays else replace(t, tile_w=w, tile_h=h)
        return textures[id(t)][1]

    def slots(all_slots) -> dict:
        return {bid: {k: sized(t) for k, t in slot.items()} for bid, slot in all_slots.items()}

    def sized_part(m, p):
        if m.color is not None or p.image is None or p.uv is None or look_of(p.image) not in looks:
            return p
        if getattr(p, "orig", None) is None and leave is not None and leave(m):
            return p
        if id(p) not in parts:
            size = dm.picture_size(p)
            stays = size is None or np.allclose(size, (w, h), rtol=1e-4)
            k = None if stays else (size[0] / w, size[1] / h)
            parts[id(p)] = p, p if stays else dm.remembered(replace(p, uv=np.asarray(p.uv, float) * k), p)
        return parts[id(p)][1]

    def sized_model(m):
        new = [sized_part(m, p) for p in m.parts]
        return replace(m, parts=new) if any(a is not b for a, b in zip(new, m.parts)) else m

    contents = []
    for d in prj.definitions:
        new = {part: slots(d.content[part]) for part in ("textures", "face_textures")
               if any(sized(t) is not t for slot in d.content.get(part, {}).values() for t in slot.values())}
        there = d.content.get("models", [])
        models = [sized_model(m) for m in there]
        if any(a is not b for a, b in zip(models, there)):
            new["models"] = models
        contents.append(new)
    models = [sized_model(m) for m in prj.models]
    changed = [q for a, b in zip(prj.models, models) for p, q in zip(a.parts, b.parts) if p is not q]
    n = len(changed)
    for b in prj.buildings:
        own, faces = prj.building_textures.get(b.id, {}), prj.building_face_textures.get(b.id, {})
        if own or faces or prj.textures:
            for fk, kind, *_rest in prj._face_records(b):
                t = faces.get(fk) or own.get(kind) or prj.textures.get(kind)
                n += t is not None and sized(t) is not t
    if not n:
        return 0
    prj.checkpoint()
    prj.textures = {k: sized(t) for k, t in prj.textures.items()}
    prj.building_textures = slots(prj.building_textures)
    prj.building_face_textures = slots(prj.building_face_textures)
    for m, new in zip(prj.models, models):
        m.parts = new.parts
    for d, new in zip(prj.definitions, contents):
        if new:
            d.content = dict(d.content, **new)
            d.signature = content_signature(d.content)
    prj.materials = list({key_of(sized(t)): sized(t) for t in kept_of(prj)}.values())
    if changed and not any(look_of(t.image) in looks for t in kept_of(prj)):
        prj.materials = [*kept_of(prj), SurfaceTexture(changed[0].image, w, h, name)]  # parts have no name of their own
    return n


def put_in_place(prj, key: str, other: str) -> int:
    """Every face with material *key* gets material *other* (one undo step). The first one stays in the list, unused,
    until Delete unused. Returns how many faces and parts changed."""
    a, b = material(prj, key), material(prj, other)
    if a is None or b is None:
        raise ValueError("That material is no longer in the design.")
    if a.key == b.key:
        return 0
    on_buildings = bool(a.buildings or a.everywhere)
    new = b.texture() if b.tile or on_buildings else SurfaceTexture(b.image, 0.0, 0.0, b.name)
    prj.checkpoint()
    n = _swap(prj, a, new, sized=b.tile is not None)
    keep = [t for t in kept_of(prj) if key_of(t) not in (a.key, b.key)]
    if b.models or b.kept or a.models:
        keep.append(new)  # before the one it replaces: model parts of the same look take the first one's name
    prj.materials = [*keep, SurfaceTexture(a.image, *(a.tile or (0.0, 0.0)), a.name)]
    return n


def unused(prj) -> list:
    return [m for m in materials_in(prj) if not m.used]


def delete_unused(prj) -> list:
    """Take the materials nothing uses out of the design (one undo step). Returns their names."""
    gone = unused(prj)
    if gone:
        prj.checkpoint()
        keys = {m.key for m in gone}
        prj.materials = [t for t in kept_of(prj) if key_of(t) not in keys]
    return [m.name for m in gone]


# ---------------------------------------------------------------------------------------------- collections
def save_collection(mats, path) -> int:
    """Write *mats* (Material) to a collection file: a zip with materials.json and their pictures as PNG."""
    from PIL import Image

    rows = []
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for i, m in enumerate(mats):
            row = {"name": m.name, "tile": list(m.tile) if m.tile else None}
            if m.rgb is not None:
                row["colour"] = m.look
            else:
                buf = io.BytesIO()
                Image.fromarray(np.ascontiguousarray(m.image)).save(buf, format="PNG")
                row["file"] = f"pictures/{i}.png"
                z.writestr(row["file"], buf.getvalue(), compress_type=zipfile.ZIP_STORED)
            rows.append(row)
        z.writestr("materials.json", json.dumps({"postterra_materials": 1, "materials": rows}, indent=1,
                                                ensure_ascii=False))
    return len(rows)


def read_collection(path) -> list:
    """The materials of a collection file as SurfaceTexture. Refuses anything that isn't one."""
    from PIL import Image

    bad = "This is not a material collection (or it is damaged)."
    out = []
    try:
        with zipfile.ZipFile(path) as z:
            info = z.getinfo("materials.json")
            if info.file_size > 20_000_000:
                raise ValueError(bad)
            doc = json.loads(z.read(info).decode("utf-8"))
            rows = doc.get("materials") if isinstance(doc, dict) and doc.get("postterra_materials") else None
            if not isinstance(rows, list):
                raise ValueError(bad)
            if len(rows) > MAX_IN_FILE:
                raise ValueError(f"The collection has {len(rows):,} materials; {MAX_IN_FILE:,} is the most.")
            for r in rows:
                if not isinstance(r, dict):
                    continue
                name = " ".join(str(r.get("name") or "").split())[:200]
                tile = r.get("tile")
                w, h = _size(tile) if isinstance(tile, list) and len(tile) == 2 else (0.0, 0.0)
                rgb = rgb_of(r.get("colour")) if r.get("colour") else None
                if rgb is not None:
                    img = colour_picture(rgb)
                elif r.get("file"):
                    pic = z.getinfo(str(r["file"]))
                    if pic.file_size > MAX_PICTURE_BYTES:
                        raise ValueError("A picture in the collection is too big.")
                    with Image.open(io.BytesIO(z.read(pic))) as im:
                        if im.width * im.height > MAX_PIXELS:
                            raise ValueError("A picture in the collection is too big.")
                        img = np.asarray(im.convert("RGBA" if "A" in im.getbands() else "RGB")).copy()
                else:
                    continue
                out.append(SurfaceTexture(img, w, h, name or default_name(look_of(img))))
    except (zipfile.BadZipFile, KeyError, UnicodeDecodeError, json.JSONDecodeError, OSError,
            Image.DecompressionBombError) as e:
        raise ValueError(bad) from e
    if not out:
        raise ValueError("There are no materials in this collection.")
    return out


def load_collection(prj, path) -> tuple:
    """Add the materials of a collection file to the design (one undo step); nothing that is painted changes.
    Returns (how many are new, how many were there already)."""
    got = read_collection(path)
    rows = materials_in(prj)
    have, taken = {m.key for m in rows}, {m.name.lower() for m in rows}
    unsized = {(m.look, m.name) for m in rows if m.tile is None}  # a model's picture: no key with a size
    new, there = [], 0
    for t in got:
        if key_of(t) in have or (look_of(t.image), t.name) in unsized:
            there += 1
            continue
        base, n = t.name, 2
        while t.name.lower() in taken:  # another material with that name: both stay
            t = replace(t, name=f"{base} ({n})")
            n += 1
        taken.add(t.name.lower())
        have.add(key_of(t))
        new.append(t)
    if new:
        prj.checkpoint()
        prj.materials = [*kept_of(prj), *new]
    return len(new), there
