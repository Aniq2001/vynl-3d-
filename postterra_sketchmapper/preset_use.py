"""Making community presets from the project and placing them back (presets.py is the file and its checks,
community.py the online side).

Sharing picks the kind: one unchanged copy of a built-in design is a small "design" preset (its sizes, look and the
parts painted on it); anything else (a drawn or ready building, a group, an edited component, an imported model)
is a "component" preset: the selection packed as the app's own component definitions (GroupOps.pack_selection,
written by projectzip.ZipWriter under content/), so it arrives editable. A copy painted on its own inside the
selection goes in as a definition of its own, so the preset looks as it does on the screen.

Placing: a design preset runs the design's own placement (a door is still pushed into the wall) with a
designs.DesignVariant carrying its painted parts; a component preset adds its definitions (add_definitions) and is
placed with place_component. Copies of one preset share one component, kept apart from the user's own components
by the attribute "preset" (a name clash gets a free name; nothing of the user's is changed)."""
from __future__ import annotations

import datetime
import hashlib
import io
import json
import zipfile
from collections.abc import Mapping
from dataclasses import fields, replace
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
from PIL import Image

from . import design_materials as dm
from . import designs as ds
from . import osm
from . import presets as pr
from .groups import content_signature
from .loaders import MeshPart

SIDES = (pr.MAX_PICTURE, 1024, 512)  # picture sizes tried when a preset would be too big to share


# ---------------------------------------------------------------------------------------------- what exists
@lru_cache(maxsize=None)
def _catalogue_design(key: str) -> str:
    """What presets.py checks of design *key*, as JSON: its category, size ranges and part names at default sizes."""
    d = ds.BY_KEY[key]
    parts = [p.name for p in ds.build(key)] if key in ds.BUILDERS else []
    return json.dumps({"category": d.category, "params": {p.key: [p.lo, p.hi] for p in d.params}, "parts": parts})


class _CatalogueDesigns(Mapping):
    """key -> what presets.py checks of that design, made when it is asked for. Its part names need the design
    built, and building all of them (about 490) froze the window for 15 to 30 s at the first save or import."""

    def __getitem__(self, key):
        if key not in ds.BY_KEY:
            raise KeyError(key)
        return json.loads(_catalogue_design(key))

    def __contains__(self, key):  # Mapping's own asks for the entry, which builds it
        return key in ds.BY_KEY

    def __iter__(self):
        return iter(ds.BY_KEY)

    def __len__(self):
        return len(ds.BY_KEY)


def catalogue() -> dict:
    """What a preset may name: every design (category, size ranges, part names at default sizes), the Designs
    panel's kinds, and the theme file's fields with their kinds of value (presets.read_preset's catalogue). Its
    designs are worked out one by one, as they are asked for; full_catalogue() is the whole of it, for a file."""
    return {"designs": _CatalogueDesigns(), "categories": list(ds.CATEGORIES), "theme_fields": _theme_fields()}


def full_catalogue() -> dict:
    """catalogue() as plain dicts, every design built (10 s or more): what --export-checks writes."""
    cat = catalogue()
    return dict(cat, designs=dict(cat["designs"]))


def _theme_fields() -> dict:
    from .ui import appearance as ap

    out = {ap.MARKER: "number:1:1"}
    for f in fields(ap.Theme):
        k = f.name
        if k in ap._COLOURS:
            out[k] = "colour"
        elif k == "blobs":
            out[k] = "colours:4"
        elif k in ap._RANGES:
            lo, hi, _kind = ap._RANGES[k]
            out[k] = f"number:{lo:g}:{hi:g}"
        elif k in ap._FLAGS or k == "builtin":
            out[k] = "bool"
        elif k == "base":
            out[k] = "choice:light|dark"
        elif k == "glass_style":
            out[k] = "choice:" + "|".join(ap.GLASS_STYLES)
        else:  # name, preset, font_family (any installed font)
            out[k] = "text"
    return out


# ---------------------------------------------------------------------------------------------- the kind
def _single_copy(prj, bids, mids):
    """The component copy (group) that is the whole selection, or None."""
    try:
        loose_b, loose_m, whole = prj._picked(bids, mids, None)
    except ValueError:
        return None
    if loose_b or loose_m or len(whole) != 1 or not whole[0].is_component:
        return None
    return whole[0]


def _design_copy(prj, bids, mids):
    """(definition, model, key, values, textured) when the selection is one copy of a design's component whose
    shape is still the design's own, else None."""
    g = _single_copy(prj, bids, mids)
    cd = prj.definition(g.definition) if g is not None else None
    if cd is None:
        return None
    a = cd.attributes
    key = a.get("design", "")
    if a.get("type") != ds.KIND or key not in ds.BUILDERS:
        return None
    c = cd.content
    if c.get("buildings") or c.get("stickers") or c.get("groups") or len(c.get("models", [])) != 1:
        return None
    if len(g.models) != 1 or g.buildings or prj.children(g.id):
        return None
    m = prj.model(g.models[0])
    values = ds.design(key).values(ds.values_from(a.get("values", "")))
    fresh = ds.build(key, values)
    if m is None or [p.name for p in m.parts] != [p.name for p in fresh]:
        return None
    if not np.allclose(dm._part_boxes(m), dm._part_boxes(SimpleNamespace(parts=fresh)), atol=1e-6):
        return None
    return cd, m, key, values, a.get("look", "plain") == "textured"


def share_kind(prj, bids, mids) -> str:
    """"design" for one copy of a built-in design that still has the design's shape (only paint changed), else
    "component"."""
    return "design" if _design_copy(prj, bids, mids) is not None else "component"


def changed_parts(model, fresh_parts) -> dict:
    """{part number: part} of *model*'s parts that differ from the design's own *fresh_parts*: another colour, a
    picture where there was none (or none where there was one), or another picture (a copied or community picture
    is never one of the app's own)."""
    out = {}
    for i, (p, q) in enumerate(zip(model.parts, fresh_parts)):
        pc = None if p.color is None else tuple(int(c) for c in p.color[:3])
        qc = None if q.color is None else tuple(int(c) for c in q.color[:3])
        if (pc != qc or (p.image is None) != (q.image is None)
                or (p.image is not None and dm.made_here(p.image) != dm.made_here(q.image))):
            out[i] = p
    return out


# ---------------------------------------------------------------------------------------------- making presets
def _meta(kind: str, info: dict) -> dict:
    return {"format": pr.FORMAT, "id": "", "kind": kind, "name": str(info.get("name", "")).strip(),
            "category": str(info.get("category", "")), "description": str(info.get("description", "")).strip(),
            "author": str(info.get("author", "")).strip(), "licence": pr.LICENCE, "app_version": osm.APP_VERSION,
            "created": datetime.date.today().isoformat(),
            "tags": [str(t).strip() for t in info.get("tags", []) if str(t).strip()]}


def _picture_bytes(img, side: int) -> bytes:
    """*img* as PNG, scaled down to at most *side* pixels a side."""
    a = np.asarray(img)
    if a.dtype != np.uint8:
        a = np.clip(a, 0, 255).astype(np.uint8)
    im = Image.fromarray(np.ascontiguousarray(a))
    if max(im.size) > side:
        f = side / max(im.size)
        im = im.resize((max(1, round(im.size[0] * f)), max(1, round(im.size[1] * f))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _scaled(img, side: int):
    a = np.asarray(img)
    if max(a.shape[:2]) <= side:
        return img
    with Image.open(io.BytesIO(_picture_bytes(a, side))) as im:
        return np.asarray(im).copy()


def _picture(blob: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(blob)) as im:
        return np.asarray(im.convert("RGBA" if "A" in im.getbands() else "RGB")).copy()


def _npz(**arrays) -> bytes:
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


def _write(build) -> bytes:
    """build(side) -> (meta, files), written as a checked preset; with smaller pictures when it is too big."""
    last = None
    for side in SIDES:
        meta, files = build(side)
        try:
            return pr.write_preset(meta, files, catalogue())
        except pr.PresetError as e:
            text = str(e)
            if not (text.startswith("too big:") or text.startswith("unpacks to more than")):
                raise
            last = text.split(": ", 1)[-1] if text.startswith("too big:") else text
    raise pr.PresetError(f"too big to share: {last}")


def make_preset(prj, bids, mids, info: dict, thumb_png: bytes) -> bytes:
    """The .ptpreset of the selection (*info*: name, category, description, tags, author; *thumb_png*: the tile
    picture). PresetError (a plain sentence naming the limit) when it can't be shared."""
    return prepare_preset(prj, bids, mids, info)(thumb_png)


def prepare_preset(prj, bids, mids, info: dict):
    """make_preset in two steps: this one reads the project (quick, on the window's thread); the pack(thumb_png) ->
    bytes it returns does the slow part (pictures, zip, checks) and is safe on any thread, whatever is edited
    meanwhile. PresetError at once when the selection is over a limit."""
    found = _design_copy(prj, bids, mids)
    if found is not None:
        return _design_preset(found, info)
    return _component_preset(prj, bids, mids, info)


def _design_preset(found, info):
    _cd, m, key, values, textured = found
    m = replace(m, parts=list(m.parts))

    def pack(thumb_png) -> bytes:
        fresh = ds.build(key, values)
        if textured:
            fresh = dm.textured(fresh)
        changed = sorted(changed_parts(m, fresh).items())

        def build(side):
            meta = _meta("design", info)
            files = {"thumb.png": thumb_png}
            parts = {}
            for n, (_i, p) in enumerate(changed):
                spec = {}
                if p.image is not None and p.uv is not None:
                    spec["mesh"] = f"content/parts/{n}.npz"
                    spec["texture"] = f"textures/{n}.png"
                    files[spec["mesh"]] = _npz(v0=np.asarray(p.vertices, float), f0=np.asarray(p.faces, np.int64),
                                               uv0=np.asarray(p.uv, float))
                    files[spec["texture"]] = _picture_bytes(p.image, side)
                if p.color is not None:
                    spec["colour"] = [int(c) for c in p.color[:3]]
                if spec:
                    parts[p.name] = spec
            meta["design"] = {"key": key, "values": {k: float(v) for k, v in values.items()}, "textured": textured,
                              "parts": parts}
            return meta, files

        return _write(build)

    return pack


def _same_models(a: dict, b: dict) -> bool:
    def key(c):
        return sorted((tuple(id(p) for p in m.parts), None if m.color is None else tuple(m.color))
                      for m in c.get("models", []))

    return key(a) == key(b)


def _definitions_of(prj, content: dict) -> tuple[dict, dict]:
    """(content with its copies' definitions resolved, {name: definition} of every definition it needs). *content*
    was packed from the scene just now: a copy in it painted on its own gets a definition of its own."""
    out = {}

    def free(base):
        name, n = f"{base} (2)", 3
        while name in out or prj.definition(name) is not None:
            name, n = f"{base} ({n})", n + 1
        return name

    def stored(cd):
        if cd.name in out:
            return
        out[cd.name] = cd
        for r in cd.content.get("groups", []):
            inner = prj.definition(r.get("definition", "")) if r.get("ref") else None
            if inner is not None:
                stored(inner)

    def resolved(c):
        groups = []
        for r in c.get("groups", []):
            r = dict(r)
            if r.get("ref"):
                r["definition"] = from_copy(r["id"], r["definition"])
            groups.append(r)
        return dict(c, groups=groups)

    def from_copy(gid, name):
        cd = prj.definition(name)
        if cd is None:
            raise pr.PresetError(f"the component {name!r} is missing from the project")
        if prj.group(gid) is None:
            stored(cd)
            return cd.name
        own = prj._pack(gid)
        if _same_models(own, cd.content):
            stored(cd)
            return cd.name
        d = replace(cd, name=free(cd.name), attributes=dict(cd.attributes), content=resolved(own))
        d.signature = content_signature(d.content)
        out[d.name] = d
        return d.name

    return resolved(content), out


def _size(content: dict) -> list:
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for b in content.get("buildings", []):
        x0, y0, x1, y1 = b.polygon.bounds
        top = b.top_z if b.top_z is not None else b.roof_z
        lo, hi = np.minimum(lo, [x0, y0, b.base_z]), np.maximum(hi, [x1, y1, top])
    for m in content.get("models", []):
        a = np.asarray(m.matrix, float)
        for p in m.parts:
            if len(p.vertices):
                V = np.asarray(p.vertices, float) @ a[:3, :3].T + a[:3, 3]
                lo, hi = np.minimum(lo, V.min(axis=0)), np.maximum(hi, V.max(axis=0))
    return [0.0, 0.0, 0.0] if not np.isfinite(lo).all() else [round(float(v), 3) for v in hi - lo]


def _shared_building(b, layer: str):
    """*b* as a preset carries it: on *layer*, its roof piece (roofs.py) joined back onto its walls as one solid, as
    presets always were (their format, checks and review stay as they are; the roof tools lift it off again)."""
    if getattr(b, "roof", None) is None:
        return replace(b, layer=layer)
    from .roofs import whole

    return replace(b, layer=layer, roof=None, solid=whole(b))


def _fitted(defs: list, side: int) -> list:
    """The definitions with every picture at most *side* pixels a side (shared pictures, parts and textures stay
    shared, so they are written once)."""
    pics, parts, textures = {}, {}, {}

    def pic(img):
        if img is None:
            return None
        if id(img) not in pics:
            pics[id(img)] = _scaled(img, side)
        return pics[id(img)]

    def part(p):
        if id(p) not in parts:
            parts[id(p)] = p if p.image is None else replace(p, image=pic(p.image))
        return parts[id(p)]

    def texture(t):
        if id(t) not in textures:
            textures[id(t)] = replace(t, image=pic(t.image))
        return textures[id(t)]

    from .project import DEFAULT_LAYER

    def source(s):  # where an imported model came from on the sharer's PC is never shared; a design's own name is
        return s if str(s or "").startswith("design:") else ""

    out = []
    for d in defs:
        c = d.content
        content = dict(c, models=[replace(m, parts=[part(p) for p in m.parts], source=source(m.source),
                                          layer=DEFAULT_LAYER) for m in c.get("models", [])],
                       buildings=[_shared_building(b, DEFAULT_LAYER) for b in c.get("buildings", [])],
                       stickers=[replace(st, image=pic(st.image)) for st in c.get("stickers", [])],
                       textures={bid: {k: texture(t) for k, t in ov.items()} for bid, ov in c.get("textures", {}).items()})
        out.append(replace(d, content=content))
    return out


def _still(d, parts: dict):
    """Definition *d* as it is now: the lists and objects an edit changes are copied (the meshes and pictures are
    not: an edit puts new ones in their place). *parts* (id -> copy) is one for all the definitions, so a part that
    models share stays one part, written once."""
    c = d.content

    def part(p):
        if id(p) not in parts:
            parts[id(p)] = replace(p)
        return parts[id(p)]

    content = {k: list(v) if isinstance(v, list) else v for k, v in c.items()}
    content["models"] = [replace(m, parts=[part(p) for p in m.parts], matrix=np.array(m.matrix, float))
                         for m in c.get("models", [])]
    content["buildings"] = [replace(b) for b in c.get("buildings", [])]
    content["stickers"] = [replace(st) for st in c.get("stickers", [])]
    content["textures"] = {bid: dict(ov) for bid, ov in c.get("textures", {}).items()}
    return replace(d, attributes=dict(d.attributes), content=content)


def _component_preset(prj, bids, mids, info):
    from .groups import ComponentDef
    from .projectzip import ZipWriter

    single = _single_copy(prj, bids, mids)
    if single is not None:
        own = prj.definition(single.definition)
        top_content = prj._pack(single.id)
        glue, cut, attributes = own.glue, own.cut_opening, dict(own.attributes)
        face, sun = own.face_camera, own.shadows_face_sun
    else:
        top_content, _axes = prj.pack_selection(bids, mids)
        glue, cut, attributes, face, sun = "none", False, {}, False, True
    top_content, defs = _definitions_of(prj, top_content)
    name = str(info.get("name", "")).strip() or "Shared component"
    base, n = name, 2
    while name in defs:
        name, n = f"{base} ({n})", n + 1
    top = ComponentDef(name=name, description=str(info.get("description", "")).strip(), glue=glue, cut_opening=cut,
                       face_camera=face, shadows_face_sun=sun, attributes=attributes, content=top_content)
    every = [top] + list(defs.values())
    seen, triangles = set(), 0
    for d in every:
        for m in d.content.get("models", []):
            for p in m.parts:
                if id(p) not in seen:
                    seen.add(id(p))
                    triangles += len(p.faces)
    if triangles > pr.MAX_TRIANGLES:
        raise pr.PresetError(f"too big to share: {triangles:,} triangles (limit {pr.MAX_TRIANGLES:,})")
    buildings = sum(len(d.content.get("buildings", [])) for d in every)
    if buildings > pr.MAX_BUILDINGS:
        raise pr.PresetError(f"too big to share: {buildings:,} buildings (limit {pr.MAX_BUILDINGS:,})")
    models = sum(len(d.content.get("models", [])) for d in every)
    copies = {}
    every = [_still(d, copies) for d in every]
    size = _size(every[0].content)

    def build(side, thumb_png):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            w = ZipWriter(z, "content/", photos=False)
            rows = [w.definition(d) for d in _fitted(every, side)]
        with zipfile.ZipFile(io.BytesIO(buf.getvalue())) as z:
            files = {n: z.read(n) for n in z.namelist()}
        files["content/content.json"] = json.dumps({"top": top.name, "definitions": rows}).encode("utf-8")
        files["thumb.png"] = thumb_png
        meta = _meta("component", info)
        meta["component"] = {"definition": top.name, "glue": glue, "cut_opening": bool(cut),
                             "size": size,
                             "counts": {"buildings": buildings, "models": models, "triangles": triangles}}
        return meta, files

    return lambda thumb_png: _write(lambda side: build(side, thumb_png))


def make_material_preset(name: str, image, tile, info: dict, thumb_png: bytes) -> bytes:
    """A "material" preset: *image* tiled every *tile* = (width, height) metres."""
    info = dict(info, name=str(info.get("name", "") or name))

    def build(side):
        meta = _meta("material", info)
        meta["material"] = {"texture": "textures/0.png", "tile": [float(tile[0]), float(tile[1])]}
        return meta, {"thumb.png": thumb_png, "textures/0.png": _picture_bytes(image, side)}

    return _write(build)


def make_theme_preset(theme, info: dict, thumb_png: bytes) -> bytes:
    """A "theme" preset of *theme* (ui.appearance.Theme), as its .pttheme file."""
    from .ui import appearance as ap

    data = json.dumps(ap.to_json(replace(theme, builtin=False)), indent=2).encode("utf-8")
    info = dict(info, name=str(info.get("name", "") or theme.name), category="Themes")

    def build(_side):
        meta = _meta("theme", info)
        meta["theme"] = {"file": "theme.pttheme", "base": theme.base}
        return meta, {"thumb.png": thumb_png, "theme.pttheme": data}

    return _write(build)


# ---------------------------------------------------------------------------------------------- placing presets
def preset_key(preset) -> str:
    """The id that keeps a preset's components together: the community's id, or (a file never sent) a hash of it."""
    pid = str(preset.meta.get("id", "") or "")
    if pid:
        return pid
    h = hashlib.sha256(json.dumps(preset.meta, sort_keys=True).encode("utf-8"))
    for name in sorted(preset.files):
        h.update(name.encode("utf-8"))
        h.update(preset.files[name])
    return "file-" + h.hexdigest()[:12]


def add_definitions(prj, preset) -> str:
    """Add a component preset's definitions to the project and return the name of its top one. A definition added
    before from the same preset is used again; a name the project already has gets a free name (the preset's own
    references follow it). Nothing of the user's changes."""
    from .projectzip import ZipReader

    if preset.kind != "component":
        raise ValueError("Only a component preset has components to add.")
    key = preset_key(preset)
    doc = json.loads(preset.files["content/content.json"])
    top = doc["top"]
    have = {d.attributes.get("preset_definition"): d for d in prj.definitions if d.attributes.get("preset") == key}
    if top in have:
        return have[top].name
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, blob in preset.files.items():
            if name.startswith("content/"):
                z.writestr(name, blob)
    with zipfile.ZipFile(io.BytesIO(buf.getvalue())) as z:
        reader = ZipReader(z)
        defs = [reader.definition(row) for row in doc["definitions"]]
    names, new = {}, []
    for d in defs:
        if d.name in have:
            names[d.name] = have[d.name].name
            continue
        original = d.name
        d.name = prj.unique_definition_name(original)
        d.attributes = dict(d.attributes, preset=key, preset_definition=original)
        names[original] = d.name
        prj.definitions.append(d)  # now taken: the next one can't get the same free name
        new.append(d)
    for d in new:
        d.content = dict(d.content, groups=[dict(r, definition=names.get(r.get("definition"), r.get("definition")))
                                            if r.get("ref") else r for r in d.content.get("groups", [])])
        d.signature = content_signature(d.content)
    return names[top]


def design_variant(preset) -> tuple:
    """(key, values, textured, variant, notes) to place a design preset with the design's own placement. A part
    name this app's design doesn't have is left out and named in *notes*."""
    d = preset.meta["design"]
    key = d["key"]
    design = ds.design(key)
    values = design.values(d.get("values", {}))
    textured = bool(d.get("textured", True))
    fresh = ds.build(key, values)
    names = [p.name for p in fresh]
    if textured:
        fresh = dm.textured(fresh)
    parts, notes = {}, []
    for name, spec in d.get("parts", {}).items():
        if name not in names:
            notes.append(f"{name}: {design.name} has no such part in this SketchMapper; left as it is")
            continue
        i = names.index(name)
        colour = tuple(int(c) for c in spec["colour"][:3]) if "colour" in spec else None
        if "mesh" in spec:
            with np.load(io.BytesIO(preset.files[spec["mesh"]]), allow_pickle=False) as npz:
                v, f = np.asarray(npz["v0"], float), np.asarray(npz["f0"], np.int64)
                uv = np.asarray(npz["uv0"], float) if "uv0" in npz.files else None
            image = _picture(preset.files[spec["texture"]]) if "texture" in spec else None
            parts[i] = MeshPart(vertices=v, faces=f, uv=uv, image=image,
                                color=colour if colour is not None else fresh[i].color, name=name)
        else:
            parts[i] = dm.painted(fresh[i], colour=colour)
    return key, values, textured, ds.DesignVariant(preset_key(preset), parts, preset.name), notes


def material_of(preset) -> tuple:
    """(name, picture, (tile width, tile height) metres) of a material preset."""
    m = preset.meta["material"]
    return preset.name, _picture(preset.files[m["texture"]]), (float(m["tile"][0]), float(m["tile"][1]))


def theme_of(preset):
    """The ui.appearance.Theme in a theme preset (nothing is saved: Use this theme saves it)."""
    from .ui import appearance as ap

    return ap.from_json(json.loads(preset.files["theme.pttheme"].decode("utf-8")))
