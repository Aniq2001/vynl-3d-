"""Community presets: the .ptpreset file (a zip) and every check it must pass.

A preset is data only: preset.json, PNG/JPG pictures, NumPy .npz arrays (read with allow_pickle=False) and JSON. It
never holds code, and nothing in it is ever run or unpickled. The same checks run in the app (before sending and
after downloading) and in the community's review jobs, so this file imports only the standard library, NumPy and
Pillow: the jobs get a byte copy of it (python -m postterra_sketchmapper.community --export-checks <dir>).

Kinds: "design" (a built-in design with its sizes and the parts painted on it), "component" (a building, group or
model, editable: the app's own component definitions in content/), "material" (one picture for the Paint Bucket),
"theme" (a .pttheme for the Theme studio). A file that breaks a rule is refused with a PresetError saying which
rule; one made by a newer app (a newer format, or a design, size, kind or category this app doesn't know) has
PresetError.newer set and says "Needs a newer SketchMapper"."""
from __future__ import annotations

import io
import json
import math
import re
import zipfile
import zlib
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

SUFFIX = ".ptpreset"
FORMAT = 1  # the file layout this app reads and writes
KINDS = ("design", "component", "material", "theme")
EXTRA_CATEGORIES = ("Models", "Materials", "Themes")  # besides the Designs panel's own kinds
LICENCE = "CC0-1.0"
MAX_PACKED = 8 * 1024 * 1024  # the .ptpreset file
MAX_UNPACKED = 64 * 1024 * 1024  # everything in it, unpacked (zip bombs)
MAX_ENTRIES = 256  # files in it
MAX_PICTURE = 2048  # pixels, each side
MAX_TRIANGLES = 200_000
MAX_BUILDINGS = 200
THUMB = 256  # the tile picture, pixels each side
MAX_NAME = 60
MAX_DESCRIPTION = 1000
MAX_AUTHOR = 40
MAX_TAGS = 10
MAX_TAG = 30
MAX_DEFINITIONS = 64
MAX_PARTS = 64  # painted parts in a design preset
MAX_MODEL_PARTS = 2000  # parts of one model in a component preset
MAX_DEPTH = 16  # components inside components (groups.MAX_DEPTH)
MAX_PLACED_COPIES = 5_000  # models and groups one placing makes, copies of copies counted
MAX_PLACED_TRIANGLES = 2_000_000  # triangles one placing makes (copies drawn again)
MAX_PLACED_STICKERS = 1_000
GLUE = ("none", "any", "horizontal", "vertical", "sloped")  # groups.GLUE_CHOICES
SURFACES = ("walls", "roof", "floor")
NEWER = "Needs a newer SketchMapper"

_NAME = r"[A-Za-z0-9_-]{1,80}"
_ALLOWED = [re.compile(p) for p in (
    r"preset\.json", r"thumb\.png", r"theme\.pttheme", r"content/content\.json",
    rf"textures/{_NAME}\.(?:png|jpg|jpeg)", rf"content/models/{_NAME}\.(?:npz|png)",
    rf"content/parts/{_NAME}\.npz", rf"content/images/{_NAME}\.png")]
_FOLDERS = {"textures/", "content/", "content/models/", "content/parts/", "content/images/"}
_ONLY_IN = (("theme.pttheme", "theme"), ("content/content.json", "component"), ("content/models/", "component"),
            ("content/images/", "component"), ("content/parts/", "design"))
_ARRAY = re.compile(r"^(v|f|uv)(r?\d+)$")  # r<i>: part i's own look before it was painted (MeshPart.orig)
_HEX = re.compile(r"^#[0-9a-fA-F]{6}$")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_ID = re.compile(r"^[a-z0-9-]{0,48}$")


class PresetError(ValueError):
    """A preset file that breaks a rule. *newer*: made by a newer SketchMapper (this one can't read it)."""

    def __init__(self, message: str, newer: bool = False):
        super().__init__(message)
        self.newer = bool(newer)


@dataclass
class Preset:
    """A checked preset: *meta* = preset.json, *files* = every other file in it (name -> bytes)."""
    meta: dict
    files: dict = field(default_factory=dict)

    @property
    def kind(self) -> str:
        return str(self.meta.get("kind", ""))

    @property
    def name(self) -> str:
        return str(self.meta.get("name", ""))


# ---------------------------------------------------------------------------------------------- reading
def read_preset(data: bytes, catalogue: dict, unknown_key: str = "error") -> tuple[Preset, list[str]]:
    """Check the .ptpreset *data* against every rule and return (preset, warnings). *catalogue* says which designs
    (sizes, part names), categories and theme fields exist. A design, size or category the catalogue doesn't know:
    *unknown_key* "error" refuses the file as made by a newer app (the app), "warn" adds a warning (review jobs).
    Anything else going wrong while checking is a PresetError too ("damaged"), never a crash."""
    try:
        return _read_preset(data, catalogue, unknown_key)
    except PresetError:
        raise
    except Exception as e:
        raise PresetError(f"damaged preset file ({type(e).__name__})") from e


def _read_preset(data, catalogue: dict, unknown_key: str) -> tuple[Preset, list[str]]:
    if not isinstance(data, (bytes, bytearray)):
        raise PresetError("not a preset file")
    if len(data) > MAX_PACKED:
        raise PresetError(f"too big: {len(data) / 2**20:.1f} MB (limit {MAX_PACKED // 2**20} MB)")
    try:
        z = zipfile.ZipFile(io.BytesIO(bytes(data)))
    except (zipfile.BadZipFile, ValueError, OSError) as e:
        raise PresetError("not a preset file (not a zip)") from e
    warnings: list[str] = []
    with z:
        files = _read_members(z)
    if "preset.json" not in files:
        raise PresetError("not a preset file (preset.json is missing)")
    meta = _json(files.pop("preset.json"), "preset.json")
    if not isinstance(meta, dict):
        raise PresetError("preset.json is not a preset description")
    kind = _check_meta(meta, catalogue, unknown_key, warnings)
    for name in files:
        for start, only in _ONLY_IN:
            if name.startswith(start) and kind != only:
                raise PresetError(f"not allowed in a {kind} preset: {name}")
    if "thumb.png" not in files:
        raise PresetError("thumb.png is missing")
    for name, blob in files.items():
        if name.endswith((".png", ".jpg", ".jpeg")):
            _check_picture(name, blob, THUMB if name == "thumb.png" else MAX_PICTURE)
    arrays, triangles = {}, 0
    for name, blob in files.items():
        if name.endswith(".npz"):
            arrays[name], n = _check_npz(name, blob)
            triangles += n
    if triangles > MAX_TRIANGLES:
        raise PresetError(f"too many triangles: {triangles:,} (limit {MAX_TRIANGLES:,})")
    if kind == "design":
        _check_design(meta, files, arrays, catalogue, unknown_key, warnings)
    elif kind == "component":
        _check_component(meta, files, arrays)
    elif kind == "material":
        _check_material(meta, files)
    else:
        _check_theme(meta, files, catalogue)
    return Preset(meta=meta, files=files), warnings


def write_preset(meta: dict, files: dict, catalogue: dict) -> bytes:
    """The .ptpreset bytes of *meta* (preset.json) and *files* (name -> bytes), checked as a download would be."""
    if "preset.json" in files:
        raise PresetError("preset.json is written from the preset's description")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("preset.json", json.dumps(meta, indent=1, ensure_ascii=False))
        for name in files:
            z.writestr(name, bytes(files[name]))
    data = buf.getvalue()
    read_preset(data, catalogue)
    return data


def _read_members(z: zipfile.ZipFile) -> dict:
    infos = z.infolist()
    if len(infos) > MAX_ENTRIES:
        raise PresetError(f"too many files: {len(infos)} (limit {MAX_ENTRIES})")
    total, seen, wanted = 0, set(), []
    for info in infos:
        name = info.filename
        if (not name or "\\" in name or name.startswith("/") or ":" in name or _CONTROL.search(name)
                or ".." in name.split("/")):
            raise PresetError(f"unsafe file name (outside the preset): {name!r}")
        if name in seen:
            raise PresetError(f"a file is in the preset twice: {name}")
        seen.add(name)
        if name.endswith("/"):
            if name not in _FOLDERS:
                raise PresetError(f"not allowed in a preset: {name}")
            continue
        if not any(p.fullmatch(name) for p in _ALLOWED):
            raise PresetError(f"not allowed in a preset: {name}")
        if info.flag_bits & 0x1:
            raise PresetError(f"locked with a password: {name}")
        if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise PresetError(f"packed in a way presets don't use: {name}")
        total += info.file_size
        wanted.append(info)
    if total > MAX_UNPACKED:
        raise PresetError(f"unpacks to more than {MAX_UNPACKED // 2**20} MB (a zip bomb?)")
    files = {}
    for info in wanted:
        try:
            with z.open(info) as f:
                blob = f.read(info.file_size + 1)
        except (zipfile.BadZipFile, zlib.error, EOFError, RuntimeError, OSError) as e:
            raise PresetError(f"damaged file in the preset: {info.filename}") from e
        if len(blob) != info.file_size:
            raise PresetError(f"damaged file in the preset: {info.filename}")
        files[info.filename] = blob
    return files


def _json(blob: bytes, name: str):
    try:
        return json.loads(blob.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError) as e:
        raise PresetError(f"{name} is not valid JSON") from e


# ---------------------------------------------------------------------------------------------- preset.json
def _unknown(what: str, unknown_key: str, warnings: list) -> None:
    if unknown_key == "warn":
        warnings.append(f"{what} is not in the catalogue (made with a newer app: update the catalogue)")
    else:
        raise PresetError(f"{NEWER} ({what})", newer=True)


def _text(meta: dict, key: str, limit: int, required: bool = False, lines: bool = False) -> str:
    v = meta.get(key, "")
    if not isinstance(v, str):
        raise PresetError(f"{key} must be text")
    if required and not v.strip():
        raise PresetError(f"{key} is empty")
    if len(v) > limit:
        raise PresetError(f"{key} is longer than {limit} characters")
    if _CONTROL.search(v.replace("\n", "").replace("\t", "") if lines else v):
        raise PresetError(f"{key} has control characters")
    return v


def _check_meta(meta: dict, catalogue: dict, unknown_key: str, warnings: list) -> str:
    fmt = meta.get("format")
    if not isinstance(fmt, int) or isinstance(fmt, bool) or fmt < 1:
        raise PresetError("format must be a whole number from 1")
    if fmt > FORMAT:
        raise PresetError(f"{NEWER} (preset format {fmt})", newer=True)
    kind = meta.get("kind")
    if not isinstance(kind, str):
        raise PresetError("kind must be text")
    if kind not in KINDS:
        raise PresetError(f"{NEWER} (kind {kind!r})", newer=True)
    _text(meta, "name", MAX_NAME, required=True)
    _text(meta, "description", MAX_DESCRIPTION, lines=True)
    _text(meta, "author", MAX_AUTHOR)
    _text(meta, "app_version", 40)
    _text(meta, "created", 40)
    if not _ID.match(_text(meta, "id", 48)):
        raise PresetError("id may hold only a-z, 0-9 and -")
    tags = meta.get("tags", [])
    if not isinstance(tags, list) or len(tags) > MAX_TAGS:
        raise PresetError(f"tags: at most {MAX_TAGS}")
    for t in tags:
        if not isinstance(t, str) or len(t) > MAX_TAG or _CONTROL.search(t):
            raise PresetError(f"each tag is text of at most {MAX_TAG} characters")
    if meta.get("licence") != LICENCE:
        raise PresetError(f"licence must be {LICENCE}: everything shared is CC0")
    category = meta.get("category")
    if not isinstance(category, str) or not category:
        raise PresetError("category must be text")
    if category not in list(catalogue.get("categories", [])) + list(EXTRA_CATEGORIES):
        _unknown(f"category {category!r}", unknown_key, warnings)
    if not isinstance(meta.get(kind), dict):
        raise PresetError(f"preset.json has no {kind!r} part")
    return kind


def _finite(v, what: str) -> float:
    if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v):
        raise PresetError(f"{what} must be a number")
    return float(v)


def _vector(v, n: int, what: str) -> list:
    if not isinstance(v, list) or len(v) != n:
        raise PresetError(f"{what} must be {n} numbers")
    return [_finite(x, what) for x in v]


def _matrix(v, what: str) -> None:
    if not isinstance(v, list) or len(v) != 4:
        raise PresetError(f"{what} must be a 4 x 4 matrix")
    for row in v:
        _vector(row, 4, what)


def _colour(v, what: str) -> None:
    if not isinstance(v, list) or len(v) not in (3, 4) or not all(
            isinstance(c, int) and not isinstance(c, bool) and 0 <= c <= 255 for c in v):
        raise PresetError(f"{what} must be 3 or 4 whole numbers 0..255")


def _file(files: dict, ref, what: str, folders: tuple) -> str:
    if not isinstance(ref, str) or not ref.startswith(folders):
        raise PresetError(f"{what} must point at a file in {' or '.join(folders)}")
    if ref not in files:
        raise PresetError(f"{what}: {ref} is missing from the preset")
    return ref


# ---------------------------------------------------------------------------------------------- pictures, arrays
def _check_picture(name: str, blob: bytes, limit: int) -> None:
    want = "PNG" if name.endswith(".png") else "JPEG"
    try:
        with Image.open(io.BytesIO(blob)) as im:
            if im.format != want:
                raise PresetError(f"picture {name} is not a {want}")
            w, h = im.size
            if w > limit or h > limit:
                raise PresetError(f"picture {name} is larger than {limit} x {limit} ({w} x {h})")
            im.load()
    except PresetError:
        raise
    except Exception as e:  # PIL raises many kinds for a broken picture
        raise PresetError(f"picture {name} does not open") from e


def _check_npz(name: str, blob: bytes) -> tuple[dict, int]:
    """{part number: (vertices, faces, has uv)} of an .npz of parts, and its triangle count."""
    try:
        with zipfile.ZipFile(io.BytesIO(blob)) as inner:
            infos = inner.infolist()
    except (zipfile.BadZipFile, ValueError, OSError) as e:
        raise PresetError(f"{name} is not an array file") from e
    if len(infos) > 3 * MAX_MODEL_PARTS or sum(i.filename.startswith("v") for i in infos) > MAX_MODEL_PARTS:
        raise PresetError(f"{name} has too many parts (limit {MAX_MODEL_PARTS:,})")
    if sum(i.file_size for i in infos) > MAX_UNPACKED:
        raise PresetError(f"{name} unpacks to more than {MAX_UNPACKED // 2**20} MB (a zip bomb?)")
    arrays = {}
    try:
        with np.load(io.BytesIO(blob), allow_pickle=False) as npz:
            for key in npz.files:
                m = _ARRAY.match(key)
                if m is None:
                    raise PresetError(f"{name}: unexpected array {key!r}")
                arrays[key] = npz[key]
    except PresetError:
        raise
    except ValueError as e:
        raise PresetError(f"{name} holds Python objects or is damaged (not allowed)") from e
    except Exception as e:
        raise PresetError(f"{name} does not open") from e
    parts, triangles = {}, 0
    for key, a in arrays.items():
        if a.dtype.hasobject:
            raise PresetError(f"{name} holds Python objects (not allowed)")
        kind, i = _ARRAY.match(key).groups()
        parts.setdefault(i if i.startswith("r") else int(i), set()).add(kind)
    for i, kinds in parts.items():
        if not {"v", "f"} <= kinds:
            raise PresetError(f"{name}: part {i} needs points (v{i}) and faces (f{i})")
        v, f = arrays[f"v{i}"], arrays[f"f{i}"]
        if v.dtype.kind != "f" or v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all():
            raise PresetError(f"{name}: v{i} must be n x 3 numbers")
        if f.dtype.kind not in "iu" or f.ndim != 2 or f.shape[1] != 3:
            raise PresetError(f"{name}: f{i} must be m x 3 whole numbers")
        if len(f) and (int(f.min()) < 0 or int(f.max()) >= len(v)):
            raise PresetError(f"{name}: faces out of range in part {i}")
        if "uv" in kinds:
            uv = arrays[f"uv{i}"]
            if uv.dtype.kind != "f" or uv.shape != (len(v), 2) or not np.isfinite(uv).all():
                raise PresetError(f"{name}: uv{i} must be n x 2 numbers, one row per point")
        triangles += len(f)
        parts[i] = (len(v), len(f), "uv" in kinds)
    return parts, triangles


# ---------------------------------------------------------------------------------------------- the kinds
def _check_design(meta, files, arrays, catalogue, unknown_key, warnings) -> None:
    d = meta["design"]
    key = d.get("key")
    if not isinstance(key, str) or not key:
        raise PresetError("design key must be text")
    known = catalogue.get("designs", {}).get(key)
    if known is None:
        _unknown(f"design {key!r}", unknown_key, warnings)
    values = d.get("values", {})
    if not isinstance(values, dict):
        raise PresetError("design values must be sizes by name")
    for pname, v in values.items():
        v = _finite(v, f"design size {pname}")
        if known is None:
            continue
        rng = known.get("params", {}).get(pname)
        if rng is None:
            _unknown(f"design size {key} {pname!r}", unknown_key, warnings)
            continue
        lo, hi = float(rng[0]), float(rng[1])
        if not lo - 1e-9 <= v <= hi + 1e-9:
            raise PresetError(f"{key} {pname} {v:g} is outside {lo:g} .. {hi:g}")
    if not isinstance(d.get("textured", True), bool):
        raise PresetError("design textured must be true or false")
    parts = d.get("parts", {})
    if not isinstance(parts, dict) or len(parts) > MAX_PARTS:
        raise PresetError(f"design parts: at most {MAX_PARTS}, by name")
    for pname, spec in parts.items():
        what = f"part {pname!r}"
        if len(pname) > 120 or not isinstance(spec, dict) or not ({"mesh", "colour"} & set(spec)):
            raise PresetError(f"{what} needs a mesh or a colour")
        if "colour" in spec:
            _colour(spec["colour"], f"{what} colour")
        if "mesh" in spec:
            mesh = _file(files, spec["mesh"], f"{what} mesh", ("content/parts/",))
            shape = arrays.get(mesh, {})
            if set(shape) != {0}:
                raise PresetError(f"{what} mesh must hold one part (v0, f0)")
            if "texture" in spec:
                _file(files, spec["texture"], f"{what} texture", ("textures/",))
                if not shape[0][2]:
                    raise PresetError(f"{what} has a picture but no uv0")
        elif "texture" in spec:
            raise PresetError(f"{what} has a picture but no mesh")


def _check_material(meta, files) -> None:
    m = meta["material"]
    _file(files, m.get("texture"), "material texture", ("textures/",))
    tile = _vector(m.get("tile"), 2, "material tile")
    if not all(0 < t <= 1000 for t in tile):
        raise PresetError("material tile must be 0..1000 m")


def _check_theme(meta, files, catalogue) -> None:
    t = meta["theme"]
    if t.get("file") != "theme.pttheme":
        raise PresetError("theme file must be theme.pttheme")
    _file(files, "theme.pttheme", "theme file", ("theme.pttheme",))
    if t.get("base") not in ("light", "dark"):
        raise PresetError("theme base must be light or dark")
    data = _json(files["theme.pttheme"], "theme.pttheme")
    if not isinstance(data, dict) or data.get("postterra_theme") != 1:
        raise PresetError("theme.pttheme is not a SketchMapper theme")
    known = catalogue.get("theme_fields", {})
    for key, v in data.items():
        if key not in known:
            raise PresetError(f"unknown theme field: {key}")
        _theme_value(key, v, known[key])


def _theme_value(key: str, v, kind: str) -> None:
    bad = PresetError(f"theme field {key}: not a {kind.split(':')[0]}")
    if kind == "colour":
        if not (isinstance(v, str) and _HEX.match(v)):
            raise bad
    elif kind.startswith("colours:"):
        if not (isinstance(v, list) and len(v) == int(kind[8:]) and all(isinstance(c, str) and _HEX.match(c)
                                                                         for c in v)):
            raise bad
    elif kind.startswith("number:"):
        _lo, _hi = kind[7:].split(":")
        if (not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v)
                or not float(_lo) <= v <= float(_hi)):
            raise PresetError(f"theme field {key}: a number {float(_lo):g} .. {float(_hi):g}")
    elif kind == "text":
        if not isinstance(v, str) or len(v) > 100 or _CONTROL.search(v):
            raise bad
    elif kind.startswith("choice:"):
        if v not in kind[7:].split("|"):
            raise PresetError(f"theme field {key}: one of {kind[7:].replace('|', ', ')}")
    elif kind == "bool":
        if not isinstance(v, bool):
            raise bad
    else:
        raise PresetError(f"theme field {key}: the catalogue's type {kind!r} is unknown")


def _check_component(meta, files, arrays) -> None:
    c = meta["component"]
    top = c.get("definition")
    if not isinstance(top, str) or not top:
        raise PresetError("component definition must be text")
    if c.get("glue", "none") not in GLUE:
        raise PresetError(f"component glue must be one of {', '.join(GLUE)}")
    if not isinstance(c.get("cut_opening", False), bool):
        raise PresetError("component cut_opening must be true or false")
    if "size" in c:
        _vector(c["size"], 3, "component size")
    if "content/content.json" not in files:
        raise PresetError("content/content.json is missing")
    doc = _json(files["content/content.json"], "content/content.json")
    if not isinstance(doc, dict) or not isinstance(doc.get("definitions"), list):
        raise PresetError("content/content.json has no definitions")
    rows = doc["definitions"]
    if not 1 <= len(rows) <= MAX_DEFINITIONS:
        raise PresetError(f"a component preset holds 1 to {MAX_DEFINITIONS} component definitions")
    if doc.get("top") != top:
        raise PresetError("content/content.json's top definition is not the one preset.json names")
    names = [r.get("name") if isinstance(r, dict) else None for r in rows]
    if not all(isinstance(n, str) and 0 < len(n) <= 120 for n in names) or len(set(names)) != len(names):
        raise PresetError("each component definition needs its own name")
    if top not in names:
        raise PresetError(f"the top definition {top!r} is not in content/content.json")
    refs, own = {}, {}
    for r in rows:
        refs[r["name"]], own[r["name"]] = _check_definition(r, files, arrays, set(names))
    buildings = sum(o["buildings"] for o in own.values())
    if buildings > MAX_BUILDINGS:
        raise PresetError(f"too many buildings: {buildings:,} (limit {MAX_BUILDINGS:,})")
    placed = _placed(names, refs, own)[top]
    for key, limit in (("buildings", MAX_BUILDINGS), ("copies", MAX_PLACED_COPIES),
                       ("triangles", MAX_PLACED_TRIANGLES), ("stickers", MAX_PLACED_STICKERS)):
        if placed[key] > limit:
            raise PresetError(f"would place too many {key}: {placed[key]:,} (limit {limit:,})")
    c["counts"] = {k: placed[k] for k in ("buildings", "models", "triangles")}  # worked out, not as the file says


def _placed(names, refs: dict, own: dict) -> dict:
    """{definition: what placing one copy makes} (buildings, models, groups, copies, triangles, stickers): each
    definition worked out once from the ones inside it, so a file of copies of copies can't take long to check.
    Refuses a definition inside itself, or nested more than MAX_DEPTH deep."""
    totals, depth, state = {}, {}, {}

    def visit(name):
        if state.get(name) == "done":
            return
        if state.get(name) == "open":
            raise PresetError(f"component {name!r} is inside itself (or nested more than {MAX_DEPTH} deep)")
        state[name] = "open"
        t, d = dict(own[name]), 0
        for inner in refs[name]:
            visit(inner)
            for k in own[name]:
                t[k] += totals[inner][k]
            d = max(d, depth[inner] + 1)
        if d > MAX_DEPTH:
            raise PresetError(f"component {name!r} is inside itself (or nested more than {MAX_DEPTH} deep)")
        t["copies"] = t["models"] + t["groups"]
        totals[name], depth[name], state[name] = t, d, "done"

    for name in names:
        visit(name)
    return totals


def _check_definition(r: dict, files, arrays, names: set) -> tuple[list, dict]:
    """The definitions *r*'s copies are of (one entry per copy), and what *r* holds itself: buildings, models,
    groups, triangles and stickers (copies' insides not counted)."""
    what = f"component {r['name']!r}"
    if r.get("glue", "none") not in GLUE:
        raise PresetError(f"{what}: glue must be one of {', '.join(GLUE)}")
    attrs = r.get("attributes", {})
    if not isinstance(attrs, dict) or not all(isinstance(k, str) and isinstance(v, str) and len(v) <= 1000
                                              for k, v in attrs.items()):
        raise PresetError(f"{what}: attributes must be text")
    c = r.get("content")
    if not isinstance(c, dict):
        raise PresetError(f"{what} has no content")
    for key in ("top_buildings", "top_models"):
        ids = c.get(key, [])
        if not isinstance(ids, list) or not all(isinstance(i, int) and not isinstance(i, bool) for i in ids):
            raise PresetError(f"{what}: {key} must be whole numbers")
    buildings = c.get("buildings", [])
    if not isinstance(buildings, list):
        raise PresetError(f"{what}: buildings must be a list")
    for b in buildings:
        _check_building(b, what)
    for m in _list(c, "models", what):
        if not isinstance(m, dict) or not _whole(m.get("id")):
            raise PresetError(f"{what}: a model is not a model (it needs a number)")
        _texts(m, ("name", "layer", "source"), f"{what} model")
        fn = _file(files, m.get("file"), f"{what} model", ("content/models/",))
        if not fn.endswith(".npz"):
            raise PresetError(f"{what}: a model's file must be .npz")
        _matrix(m.get("matrix"), f"{what} model matrix")
        if m.get("color") is not None:
            _colour(m["color"], f"{what} model colour")
        parts = m.get("parts", [])
        if not isinstance(parts, list):
            raise PresetError(f"{what}: model parts must be a list")
        for i, p in enumerate(parts):
            if i not in arrays.get(fn, {}):
                raise PresetError(f"{what}: {fn} has no part {i}")
            if not isinstance(p, dict):
                raise PresetError(f"{what}: a model part is not a part")
            if p.get("image") is not None:
                _file(files, p["image"], f"{what} part picture", ("content/models/", "content/images/",
                                                                  "textures/"))
            if p.get("color") is not None:
                _colour(p["color"], f"{what} part colour")
            o = p.get("orig")
            if o is not None:  # the part's own look before it was painted
                if not isinstance(o, dict) or f"r{i}" not in arrays.get(fn, {}):
                    raise PresetError(f"{what}: {fn} has no own look for part {i}")
                if o.get("image") is not None:
                    _file(files, o["image"], f"{what} part picture", ("content/models/", "content/images/",
                                                                      "textures/"))
                if o.get("color") is not None:
                    _colour(o["color"], f"{what} part colour")
    for st in _list(c, "stickers", what):
        if not isinstance(st, dict):
            raise PresetError(f"{what}: a sticker is not a sticker")
        _texts(st, ("name",), f"{what} sticker")
        _file(files, st.get("file"), f"{what} sticker", ("content/images/",))
        _vector(st.get("center"), 3, f"{what} sticker centre")
        _vector(st.get("normal"), 3, f"{what} sticker direction")
        for key in ("width", "height", "rotation", "opacity"):
            _finite(st.get(key), f"{what} sticker {key}")
    textures = c.get("textures", {})
    if not isinstance(textures, dict):
        raise PresetError(f"{what}: textures must be by building")
    for _bid, ov in textures.items():
        if not isinstance(ov, dict):
            raise PresetError(f"{what}: textures must be by surface")
        for surface, t in ov.items():
            if surface not in SURFACES or not isinstance(t, dict):
                raise PresetError(f"{what}: unknown surface {surface!r}")
            _file(files, t.get("file"), f"{what} texture", ("content/images/", "textures/"))
            if _finite(t.get("tile_w"), f"{what} texture tile") <= 0 or _finite(t.get("tile_h"), "tile") <= 0:
                raise PresetError(f"{what}: texture tiles must be above 0")
    refs = []
    groups = _list(c, "groups", what)
    for g in groups:
        if not isinstance(g, dict) or not _whole(g.get("id")):
            raise PresetError(f"{what}: a group is not a group (it needs a number)")
        if g.get("parent") is not None and not _whole(g["parent"]):
            raise PresetError(f"{what}: a group's parent must be a group number")
        for key in ("buildings", "models"):
            ids = g.get(key, [])
            if not isinstance(ids, list) or not all(_whole(i) for i in ids):
                raise PresetError(f"{what}: a group's {key} must be whole numbers")
        _texts(g, ("name", "definition"), f"{what} group")
        if "locked" in g and not isinstance(g["locked"], bool):
            raise PresetError(f"{what}: a group's locked must be true or false")
        if "glue_axis" in g:
            _vector(g["glue_axis"], 3, f"{what} group glue axis")
        _matrix(g.get("matrix"), f"{what} group matrix")
        if g.get("ref"):
            if not isinstance(g.get("definition"), str) or g["definition"] not in names:
                raise PresetError(f"{what} refers to a component not in the preset: {g.get('definition')!r}")
            refs.append(g["definition"])
    models = _list(c, "models", what)
    triangles = sum(arrays[m["file"]][i][1] for m in models for i in range(len(m.get("parts", []))))
    return refs, {"buildings": len(buildings), "models": len(models), "groups": len(groups),
                  "triangles": int(triangles), "stickers": len(_list(c, "stickers", what))}


def _whole(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _texts(row: dict, keys, what: str) -> None:
    """Each of *keys* that *row* has must be text."""
    for key in keys:
        if key in row and row[key] is not None and not isinstance(row[key], str):
            raise PresetError(f"{what}: {key} must be text")


def _list(c: dict, key: str, what: str) -> list:
    v = c.get(key, [])
    if not isinstance(v, list):
        raise PresetError(f"{what}: {key} must be a list")
    return v


def _check_building(b, what: str) -> None:
    if not isinstance(b, dict) or not isinstance(b.get("id"), int):
        raise PresetError(f"{what}: a building is not a building")
    shape = b.get("wkt")
    if not isinstance(shape, str) or not shape.startswith("POLYGON") or len(shape) > 2_000_000:
        raise PresetError(f"{what}: a building's outline must be a POLYGON")
    try:
        import shapely

        if shapely.from_wkt(shape).geom_type != "Polygon":
            raise ValueError(shape[:40])
    except Exception as e:
        raise PresetError(f"{what}: a building's outline is damaged") from e
    _texts(b, ("name", "layer"), f"{what} building")
    _finite(b.get("base_z"), f"{what} building base")
    _finite(b.get("roof_z"), f"{what} building roof")
    if b.get("top_z") is not None:
        _finite(b["top_z"], f"{what} building top")
    solid = b.get("solid")
    if solid is None:
        return
    if not isinstance(solid, dict) or not isinstance(solid.get("v"), list) or not isinstance(solid.get("f"), list):
        raise PresetError(f"{what}: a building's faces are damaged")
    n = len(solid["v"])
    for p in solid["v"]:
        _vector(p, 3, f"{what} building point")
    for face in solid["f"]:
        if not isinstance(face, list) or not face:
            raise PresetError(f"{what}: a building's faces are damaged")
        for loop in face:
            if not isinstance(loop, list) or len(loop) < 3 or not all(
                    isinstance(i, int) and not isinstance(i, bool) and 0 <= i < n for i in loop):
                raise PresetError(f"{what}: a building's faces are out of range")
