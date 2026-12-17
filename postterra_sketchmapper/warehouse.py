"""The 3D Warehouse: ready-made 3D models to search and put in the design, as in SketchUp.

One search looks through every place models come from:

* Free models from Poly Haven (https://polyhaven.com, all CC0): its public API lists about 500 models (furniture,
  plants, props, lights, rocks ...). The list is fetched at most once a day; a model is downloaded once (its glTF
  at 1K textures, every file checked against Poly Haven's MD5) and kept, so it places again with no internet.
  Poly Haven's API terms: free for any use, commercial too, as long as each request names the app (the fetcher's
  User-Agent) and the app says where the models come from (PH_CREDIT, shown under the list).
* My warehouse: what the user saved (Save to My warehouse): component presets (.ptpreset, presets.py) in
  <warehouse>/mine, editable when placed (buildings stay buildings).
* Downloaded: model files brought in by hand or downloaded from SketchUp's 3D Warehouse, kept in <warehouse>/files.
  Trimble's 3D Warehouse has no public API and its downloads need the user's own Trimble ID, so the app never reads
  its pages: it opens a search there (in the user's browser, or in a web view the user signs in to themselves) and
  takes the .skp / .dae / .kmz / .glb / .zip files the user downloads (new_downloads watches the Downloads folder).
* Model library: model files the user put in the old Model library folder (<app data>/models).
* Designs: the app's own designs (designs.py): doors, windows, stairs, ready buildings ...

A model file is placed as a component (definition_for / place): one definition per warehouse model, found again by
its attribute "warehouse" = the item's key, so copies share it; placing is ONE undo step, and an Undo of the first
copy also takes the new definition away.

No Qt here: the fetcher is ui.mappicker.NetworkFetcher in the app (get(url, done(data, offline))), a fake one in
the tests."""
from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import tempfile
import time
import urllib.parse
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath

import numpy as np

PH_API = "https://api.polyhaven.com"
PH_LIST = PH_API + "/assets?type=models"
PH_SITE = "https://polyhaven.com"
PH_CREDIT = "Free models from Poly Haven (CC0)"
PH_THUMB_HOST = "cdn.polyhaven.com"
PH_FILE_HOST = "dl.polyhaven.org"
SKETCHUP_SITE = "https://3dwarehouse.sketchup.com/"
RESOLUTION = "1k"  # Poly Haven texture size taken: 1024 px pictures are plenty in a design
THUMB = 256  # px, the pictures fetched (tiles and the details)
LIBRARY_AGE = 5.0  # seconds: the Model library folder (and its sub-folders) is looked at again at most this often
LIST_AGE = 24 * 3600.0  # seconds: Poly Haven's list is fetched again at most once a day (unless Refresh)
MAX_TRIANGLES = 1_000_000  # heavier models (some scanned trees have millions) are left out: they would slow the app
MAX_DOWNLOAD = 150 * 1024 * 1024  # bytes: one Poly Haven model, all its files
MAX_FILE = 500 * 1024 * 1024  # bytes: a model file brought in (and everything unpacked from a zip)
PLACE_MAX = 100 * 1024 * 1024  # bytes: a model dropped or opened bigger than this (a scan, a city) opens as before
MAX_PLACE_TRIANGLES = 3_000_000  # a model file with more is refused (the 3D view would crawl)
MAX_THUMB = 400 * 1024
WATCH_EXTS = (".skp", ".dae", ".kmz", ".glb", ".zip")  # what a 3D Warehouse download can be (one file each)
INSIDE_ZIP = (".skp", ".glb", ".gltf", ".dae", ".obj", ".stl", ".ply")  # a zip's model, best first
SOURCES = ("polyhaven", "mine", "files", "folder", "designs")
SOURCE_LABEL = {"polyhaven": "Poly Haven", "mine": "My warehouse", "files": "Downloaded", "folder": "Model library",
                "designs": "Designs"}
SKETCHUP = "SketchUp 3D Warehouse"  # an Item.origin: downloaded from Trimble's 3D Warehouse
_ID = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
_REL = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_. -]*(?:/[A-Za-z0-9_][A-Za-z0-9_. -]*)*$")
_MD5 = re.compile(r"^[0-9a-f]{32}$")
_UNSAFE = re.compile(r'[\\/:*?"<>|\x00-\x1f]')


@dataclass
class Item:
    """One model in the warehouse. *key* is unique and stable: "polyhaven:<id>", "mine:<file>", "file:<file>",
    "folder:<path>", "design:<key>"."""
    key: str
    source: str  # one of SOURCES
    name: str
    category: str = ""
    tags: list = field(default_factory=list)
    author: str = ""
    licence: str = ""
    description: str = ""
    page: str = ""  # a web page about it
    origin: str = ""  # files: where it came from ("SketchUp 3D Warehouse", "a file")
    thumb_url: str = ""
    thumb_path: str = ""
    path: str = ""  # the file on this PC (downloaded, saved or brought in); "" until downloaded
    size_m: tuple = ()  # (width, depth, height) in metres when known
    triangles: int = 0
    popularity: int = 0

    @property
    def ident(self) -> str:
        return self.key.split(":", 1)[1]

    @property
    def credit(self) -> str:
        """Where it comes from, for the details and the component's description."""
        if self.source == "polyhaven":
            by = f" by {self.author}" if self.author else ""
            return f"Poly Haven{by} (CC0)"
        if self.source == "files" and self.origin:
            return self.origin
        return SOURCE_LABEL.get(self.source, self.source)


def safe_name(name: str, fallback: str = "model") -> str:
    """A file name Windows, macOS and Linux all accept."""
    s = _UNSAFE.sub("_", str(name)).strip().rstrip(". ")[:80]
    s = s or fallback
    return "_" + s if s.split(".")[0].upper() in {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
                                                  *(f"LPT{i}" for i in range(1, 10))} else s


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    try:
        part.write_bytes(data)
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)


# ---------------------------------------------------------------------------------------------- Poly Haven
def ph_page(pid: str) -> str:
    return f"{PH_SITE}/a/{urllib.parse.quote(pid)}"


def ph_files_url(pid: str) -> str:
    return f"{PH_API}/files/{urllib.parse.quote(pid)}"


def _https_on(url, host: str) -> bool:
    try:
        u = urllib.parse.urlsplit(str(url))
    except ValueError:
        return False
    return u.scheme == "https" and u.hostname == host and not u.username and not u.password


def ph_thumb(url: str, side: int = THUMB) -> str:
    """Poly Haven's thumbnail address at *side* px, as PNG (its list gives WebP), or "" when it is not theirs."""
    if not _https_on(url, PH_THUMB_HOST):
        return ""
    u = urllib.parse.urlsplit(url)
    q = [(k, v) for k, v in urllib.parse.parse_qsl(u.query) if k not in ("width", "height", "format")]
    q = [("width", str(int(side))), ("height", str(int(side)))] + q
    return urllib.parse.urlunsplit((u.scheme, u.netloc, u.path, urllib.parse.urlencode(q), ""))


def _num(v, default=0.0) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def parse_polyhaven(data) -> list[Item]:
    """The models in Poly Haven's /assets?type=models answer (a dict id -> asset; the answer's bytes, or the dict
    already read). Anything odd is left out, and so are models over MAX_TRIANGLES."""
    if isinstance(data, dict):
        doc = data
    else:
        try:
            doc = json.loads(bytes(data).decode("utf-8"))
        except (UnicodeDecodeError, ValueError, TypeError):
            return []
    out = []
    for pid, a in (doc.items() if isinstance(doc, dict) else ()):
        if not isinstance(a, dict) or not _ID.match(str(pid)) or a.get("type", 2) != 2:
            continue
        tris = int(_num(a.get("polycount")))
        if tris > MAX_TRIANGLES:
            continue
        cats = [str(c) for c in a.get("categories") or [] if isinstance(c, str) and not c.startswith("collection")]
        tags = [str(t) for t in a.get("tags") or [] if isinstance(t, str)][:24]
        authors = a.get("authors") if isinstance(a.get("authors"), dict) else {}
        dims = a.get("dimensions") if isinstance(a.get("dimensions"), list) else []
        size = tuple(round(_num(d) / 1000.0, 3) for d in dims[:3]) if len(dims) >= 3 else ()  # mm -> m
        category = str(a.get("category") or "").replace("/", " › ") or (cats[0].title() if cats else "")
        out.append(Item(key=f"polyhaven:{pid}", source="polyhaven", name=str(a.get("name") or pid)[:80],
                        category=category[:80], tags=cats + [t for t in tags if t not in cats],
                        author=", ".join(str(k) for k in authors)[:80], licence="CC0",
                        description=str(a.get("description") or "")[:600], page=ph_page(pid),
                        thumb_url=ph_thumb(a.get("thumbnail_url", "")), size_m=size, triangles=tris,
                        popularity=int(_num(a.get("download_count")))))
    return out


@dataclass
class Download:
    rel: str  # path inside the model's folder
    url: str
    size: int
    md5: str


def ph_plan(data, resolution: str = RESOLUTION) -> list[Download]:
    """The files of a model's glTF at *resolution* (else the smallest there is) from Poly Haven's /files/<id>
    answer: the .gltf first, then what it includes (.bin, textures). ValueError (a sentence) when the answer is
    odd, a file would land outside the model's folder, comes from elsewhere, or it is all too big."""
    try:
        doc = json.loads(bytes(data).decode("utf-8"))
        sizes = doc["gltf"]
    except (UnicodeDecodeError, ValueError, TypeError, KeyError) as e:
        raise ValueError("Poly Haven's answer has no glTF files for it") from e
    if not isinstance(sizes, dict) or not sizes:
        raise ValueError("Poly Haven has no glTF files for it")

    def k(res):
        m = re.match(r"^(\d+)k$", str(res))
        return int(m.group(1)) if m else 10 ** 6

    res = resolution if resolution in sizes else min(sizes, key=k)
    main = sizes[res].get("gltf") if isinstance(sizes[res], dict) else None
    if not isinstance(main, dict):
        raise ValueError("Poly Haven's answer has no glTF file for it")
    rows = [(PurePosixPath(urllib.parse.urlsplit(str(main.get("url", ""))).path).name, main)]
    rows += list((main.get("include") or {}).items())
    out, seen, total = [], set(), 0
    for rel, f in rows:
        rel = str(rel)
        if not isinstance(f, dict) or not _REL.match(rel) or ".." in rel.split("/") or rel.lower() in seen:
            raise ValueError(f"Poly Haven's file list is odd ({rel[:60]!r})")
        url, md5 = str(f.get("url", "")), str(f.get("md5", "")).lower()
        size = int(_num(f.get("size"), -1))
        if not _https_on(url, PH_FILE_HOST) or not _MD5.match(md5) or size < 0:
            raise ValueError(f"Poly Haven's file list is odd ({rel[:60]!r})")
        seen.add(rel.lower())
        total += size
        out.append(Download(rel, url, size, md5))
    if not out[0].rel.lower().endswith(".gltf"):
        raise ValueError("Poly Haven's glTF file is missing")
    if total > MAX_DOWNLOAD:
        raise ValueError(f"it is too big to download here ({total / 2 ** 20:.0f} MB)")
    return out


def md5_ok(blob: bytes, md5: str) -> bool:
    return hashlib.md5(bytes(blob)).hexdigest() == str(md5).lower()  # noqa: S324 - Poly Haven's own check sums


# ---------------------------------------------------------------------------------------------- searching
def _words(text: str) -> list[str]:
    return [w for w in re.split(r"[^\w]+", str(text).casefold()) if w]


def _hits(word: str, tokens) -> bool:
    stem = word[:-1] if len(word) > 3 and word.endswith("s") else word  # chairs finds chair
    return any(t.startswith(stem) for t in tokens)  # (the stem is the start of the word itself)


def _tokens(it: Item) -> tuple:
    """The item's words for searching (name, tags, category, description + source), split once and kept on it."""
    tok = it.__dict__.get("_search_words")
    if tok is None:
        tok = (_words(it.name), [w for t in it.tags for w in _words(t)], _words(it.category),
               _words(it.description) + _words(SOURCE_LABEL.get(it.source, "")))
        it.__dict__["_search_words"] = tok
    return tok


def search(items, query: str = "", sources=None) -> list[Item]:
    """The items that match every word of *query* (a word matches the start of a word in the name, tags, category
    or description), best first: name matches, then tags, category, description; popular ones first among equals.
    No words: all of them, popular and then by name. *sources*: only these (None: all)."""
    pool = [it for it in items if sources is None or it.source in sources]
    words = _words(query)
    if not words:
        return sorted(pool, key=lambda it: (-it.popularity, it.name.casefold()))
    found = []
    for it in pool:
        name, tags, cat, desc = _tokens(it)
        score = 0.0
        for w in words:
            if _hits(w, name):
                score += 8
            elif _hits(w, tags):
                score += 4
            elif _hits(w, cat):
                score += 2
            elif _hits(w, desc):
                score += 1
            else:
                break
        else:
            if " ".join(name).startswith(" ".join(words)):
                score += 3
            found.append((-(score + math.log10(1 + max(0, it.popularity)) / 10), it.name.casefold(), it))
    return [it for *_k, it in sorted(found, key=lambda r: (r[0], r[1]))]


# ---------------------------------------------------------------------------------------------- the Downloads folder
def downloads_folder() -> Path:
    """The user's Downloads folder (Windows' known folder when it was moved, else ~/Downloads)."""
    try:
        import ctypes
        from ctypes import wintypes

        class GUID(ctypes.Structure):
            _fields_ = [("a", wintypes.DWORD), ("b", wintypes.WORD), ("c", wintypes.WORD), ("d", ctypes.c_ubyte * 8)]

        fid = GUID(0x374DE290, 0x123F, 0x4565, (ctypes.c_ubyte * 8)(0x91, 0x64, 0x39, 0xC4, 0x92, 0x5E, 0x46, 0x7B))
        out = ctypes.c_wchar_p()
        if ctypes.windll.shell32.SHGetKnownFolderPath(ctypes.byref(fid), 0, None, ctypes.byref(out)) == 0:
            path = Path(out.value)
            ctypes.windll.ole32.CoTaskMemFree(out)
            return path
    except (AttributeError, OSError):
        pass
    return Path.home() / "Downloads"


def accept_download(name: str) -> bool:
    """True for a file a 3D Warehouse download may be that this app takes in (a model, or a zip of one)."""
    return Path(str(name)).suffix.lower() in WATCH_EXTS


def new_downloads(folder, since: float, seen=()) -> list[Path]:
    """Model files in *folder* (not its sub-folders) changed at or after *since* (a time.time()), not in *seen*,
    finished (not empty, not a browser's .crdownload / .part), oldest first."""
    out = []
    try:
        entries = list(Path(folder).iterdir())
    except OSError:
        return out
    seen = {str(s) for s in seen}
    for p in entries:
        try:
            if p.suffix.lower() not in WATCH_EXTS or str(p) in seen or not p.is_file():
                continue
            st = p.stat()
        except OSError:
            continue
        if st.st_mtime >= since and 0 < st.st_size <= MAX_FILE:
            out.append((st.st_mtime, p))
    return [p for _t, p in sorted(out)]


# ---------------------------------------------------------------------------------------------- reading a model file
def _safe_extract(z: zipfile.ZipFile, folder: Path) -> list[Path]:
    """Every member of *z* into *folder*, refusing names that leave it and archives too big unpacked."""
    total, out = 0, []
    root = folder.resolve()
    for info in z.infolist():
        if info.is_dir():
            continue
        total += info.file_size
        if total > MAX_FILE:
            raise ValueError("it unpacks to more than 500 MB")
        target = (folder / info.filename).resolve()
        if root not in target.parents:
            raise ValueError(f"it holds a file that would land outside its folder ({info.filename[:60]})")
        target.parent.mkdir(parents=True, exist_ok=True)
        with z.open(info) as src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst)
        out.append(target)
    return out


def _zip_model(path: Path, work: Path) -> Path:
    try:
        with zipfile.ZipFile(path) as z:
            files = _safe_extract(z, work)
    except (zipfile.BadZipFile, OSError) as e:
        raise ValueError(f"{path.name} can't be unpacked: {e}") from e
    for ext in INSIDE_ZIP:
        found = sorted((p for p in files if p.suffix.lower() == ext), key=lambda p: (len(p.parts), str(p)))
        if found:
            return found[0]
    raise ValueError(f"{path.name} has no 3D model in it (.skp, .dae, .glb, .obj …)")


def _kmz_model(path: Path, work: Path):
    """(MeshModel, unit scale, KmlModel) of the first 3D model in a Google Earth KMZ."""
    from . import kmz_import as kz
    from .loaders import declared_unit_scale, load_mesh

    kf = kz.read_kml(path)
    base, root, packed = kz._unpack(kf, work)
    for km in kf.models:
        f = kz._model_file(km, base, root, packed)
        if f is not None:
            return load_mesh(f), declared_unit_scale(f) or 1.0, km
    raise ValueError(f"{path.name} has no 3D model in it (only places or outlines).")


def goes_on_mouse(path) -> bool:
    """True when a file dropped on PostTerra (its icon or window) or handed over by a second start is a model to put
    on the mouse in the open design, as a 3D Warehouse download is: a model file this app reads (not a .gltf, which
    needs the files beside it), a .zip with a model in it, or a Google Earth .kmz with a .dae model in it, at most
    PLACE_MAX bytes. Anything else (scans, drawings, projects, folders, map-only .kmz) opens as before. Only the
    names in an archive are read; nothing is unpacked."""
    path = Path(path)
    ext = path.suffix.lower()
    try:
        if not path.is_file() or path.stat().st_size > PLACE_MAX:
            return False
        if ext in (".zip", ".kmz"):
            want = INSIDE_ZIP if ext == ".zip" else (".dae",) if ".dae" in _model_exts() else ()
            with zipfile.ZipFile(path) as z:
                return any(PurePosixPath(n).suffix.lower() in want for n in z.namelist())
    except (zipfile.BadZipFile, OSError):
        return False
    return ext != ".gltf" and ext in _model_exts()


def model_parts(path) -> tuple[list, tuple]:
    """A model file's parts in metres, Z up, the middle of its base at the origin, and its size (w, d, h).
    .kmz (Google Earth, as 3D Warehouse gives it) and .zip (a COLLADA model with its pictures) are unpacked first.
    ValueError (a sentence) when it can't be used; SketchUpUnavailable passes through (an old .skp)."""
    from .loaders import MeshPart, PointCloud, declared_unit_scale, load_mesh

    path = Path(path)
    if not path.is_file():
        raise ValueError(f"{path.name} was not found.")
    ext = path.suffix.lower()
    with tempfile.TemporaryDirectory(prefix="pt_wh_", ignore_cleanup_errors=True) as tmp:
        work = Path(tmp)
        try:
            if ext == ".kmz":
                from . import kmz_import as kz

                data, unit, km = _kmz_model(path, work)
                parts, _base = kz._model_parts(data, km, unit)
                unit = 1.0  # _model_parts used it
            else:
                f = _zip_model(path, work) if ext == ".zip" else path
                data = load_mesh(f)
                unit = (declared_unit_scale(f) or 1.0) if f.suffix.lower() == ".dae" else 1.0
                if isinstance(data, PointCloud):
                    raise ValueError(f"{path.name} is a point cloud, not a 3D model.")
                parts = list(data.parts)
        except ValueError:
            raise
        except Exception as e:  # noqa: BLE001 - a broken file
            if type(e).__name__ == "SketchUpUnavailable":
                raise
            raise ValueError(f"{path.name} can't be read: {e}") from e
    parts = [p for p in parts if len(p.faces)]
    if not parts:
        raise ValueError(f"{path.name} has no surfaces (triangles).")
    tris = sum(len(p.faces) for p in parts)
    if tris > MAX_PLACE_TRIANGLES:
        raise ValueError(f"{path.name} is too heavy to place ({tris:,} triangles; at most {MAX_PLACE_TRIANGLES:,}).")
    allv = np.vstack([np.asarray(p.vertices, float) for p in parts]) * unit
    lo, hi = allv.min(axis=0), allv.max(axis=0)
    base = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    local = [MeshPart(vertices=np.asarray(p.vertices, float) * unit - base, faces=np.asarray(p.faces, np.int64),
                      uv=p.uv, image=p.image, color=p.color, name=p.name or f"part{i}") for i, p in enumerate(parts)]
    return local, tuple(round(float(s), 3) for s in hi - lo)


# ---------------------------------------------------------------------------------------------- placing
def definition_for(prj, item: Item, parts) -> tuple[str, bool]:
    """The component that holds warehouse model *item* (made from *parts* when the project has none yet):
    (its name, made now?). It is found again by its attribute "warehouse" = item.key."""
    from .groups import ComponentDef, content_signature
    from .project import ModelObject

    for d in prj.definitions:
        if d.attributes.get("warehouse") == item.key and d.content.get("models"):
            return d.name, False
    model = ModelObject(id=1, name=item.name, parts=list(parts), matrix=np.eye(4), layer=prj.current_layer,
                        source=f"warehouse:{item.key}")
    content = {"top_buildings": [], "top_models": [1], "buildings": [], "models": [model], "stickers": [],
               "groups": [], "textures": {}}
    attributes = {"warehouse": item.key, "type": "3D Warehouse model", "source": item.credit}
    if item.page:
        attributes["url"] = item.page
    if item.licence:
        attributes["licence"] = item.licence
    description = item.description or item.name
    d = ComponentDef(name=prj.unique_definition_name(item.name), description=f"{description} · {item.credit}",
                     glue="none", attributes=attributes, content=content)
    d.signature = content_signature(content)
    prj.definitions.append(d)
    return d.name, True


def place(prj, item: Item, parts, point, normal=(0.0, 0.0, 1.0), parent=None):
    """A copy of warehouse model *item* standing at *point* (on a face with *normal*), inside group *parent*: ONE
    undo step (Undo also takes a definition made for it away). Returns the new copy (a groups.Group). On any
    failure the project is left as it was (ValueError for the user)."""
    before, undo, redo = prj._state(), len(prj._undo), list(prj._redo)
    try:
        name, new = definition_for(prj, item, parts)
        matrix, axis = prj.glue_matrix(name, np.asarray(point, float), np.asarray(normal, float))
        g = prj.place_component(name, matrix, parent=parent, glue_axis=axis)
    except Exception as e:
        prj._restore(before)
        del prj._undo[undo:]
        prj._redo[:] = redo
        if isinstance(e, ValueError):
            raise
        raise ValueError(f"{item.name} could not be placed ({type(e).__name__}: {e}).") from e
    if new and len(prj._undo) > undo:  # the step's "before" is the project without the new component
        snap = prj._undo[-1]
        snap["definitions"] = [d for d in snap["definitions"] if d.name != name]
    return g


# ---------------------------------------------------------------------------------------------- the warehouse
class Warehouse:
    """The warehouse as this PC knows it, kept in *folder*:

    * polyhaven/list.json (the list, with the time it was fetched), polyhaven/<id>/ (a downloaded model; done.json
      is written last), thumbs/<key hash>.png (pictures);
    * mine/<name>.ptpreset (My warehouse); files/<name>.<ext> + <name>.json (brought in / downloaded).

    *fetcher*.get(url, done(data, offline)) fetches; *api_get* (url, done) is used for Poly Haven's API (the app
    spaces those requests out); *library*: the Model library folder; *now*: the clock (tests)."""

    def __init__(self, folder, fetcher, api_get=None, library=None, now=time.time, stream_only: bool = False):
        self.folder = Path(folder)
        self.fetcher = fetcher
        self.api_get = api_get or (fetcher.get if fetcher is not None else None)
        self.library = Path(library) if library else None
        self.now = now
        self.stream_only = bool(stream_only)
        self._ph: list | None = None
        self._ph_fetched = 0.0  # when the list in memory was fetched from Poly Haven
        self._busy: dict = {}  # item key -> callbacks waiting for its download
        self._seen: dict = {}  # file -> ((modified, size), its Item): saved and brought-in models read once
        self._library: tuple = (-1.0, [])  # (when looked at, items): the Model library folder

    def _cache_targets(self) -> list[Path]:
        """Re-downloadable cache folders (never touches user-owned mine/ or files/)."""
        return [
            self.folder / "polyhaven",
            self.folder / "thumbs",
            self.folder / "web_cache",
            self.folder / "web_profile_cache",
        ]

    def cache_stats(self) -> tuple[int, int]:
        """Return ``(file_count, total_bytes)`` used by re-downloadable 3D Warehouse caches."""
        files, total = 0, 0
        for p in self._cache_targets():
            if not p.is_dir():
                continue
            for child in p.rglob("*"):
                if child.is_file():
                    try:
                        total += child.stat().st_size
                        files += 1
                    except OSError:
                        pass
        return files, total

    def clear_cache(self) -> tuple[int, int]:
        """Clear re-downloadable 3D Warehouse cache files (keeps My warehouse and Downloaded files)."""
        files, total = self.cache_stats()
        for p in self._cache_targets():
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
        return files, total

    # ------------------------------------------------------------------ Poly Haven's list
    def _ph_list_path(self) -> Path:
        return self.folder / "polyhaven" / "list.json"

    def _ph_cached(self) -> tuple[list, float]:
        try:
            doc = json.loads(self._ph_list_path().read_bytes().decode("utf-8"))
            return parse_polyhaven(doc["models"]), float(doc["fetched"])
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return [], 0.0

    def _ph_load(self):
        """The kept list into memory (read from disk once)."""
        if self._ph is None:
            self._ph, self._ph_fetched = self._ph_cached()

    def polyhaven_items(self) -> list[Item]:
        """Poly Haven's models as last fetched (none before the first fetch)."""
        self._ph_load()
        return list(self._ph)

    def refresh_polyhaven(self, done, force: bool = False):
        """Fetch Poly Haven's list when it is over a day old (or *force*); done(items, status) with status "ok"
        (fresh), "cached" (young enough), "offline" or "failed" (the kept list, maybe empty)."""
        self._ph_load()
        items = self._ph
        if items and not force and self.now() - self._ph_fetched < LIST_AGE:
            done(list(items), "cached")
            return

        def got(data, offline):
            fresh = parse_polyhaven(data) if data is not None else []
            if not fresh:
                done(list(self._ph or []), "offline" if offline else "failed")
                return
            if not self.stream_only:
                try:
                    raw = json.loads(bytes(data).decode("utf-8"))
                    _write_atomic(self._ph_list_path(), json.dumps({"fetched": self.now(), "models": raw}).encode())
                except (OSError, ValueError):
                    pass  # not kept: fetched again next time
            self._ph, self._ph_fetched = fresh, self.now()
            done(list(fresh), "ok")

        self.api_get(PH_LIST, got)

    # ------------------------------------------------------------------ pictures
    def _thumb_path(self, item: Item) -> Path:
        return self.folder / "thumbs" / (hashlib.sha1(item.key.encode("utf-8")).hexdigest()[:20] + ".png")

    def kept_thumb(self, item: Item) -> Path | None:
        """The item's picture file on this PC, if there is one (read it on any thread)."""
        for p in (Path(item.thumb_path) if item.thumb_path else None, self._thumb_path(item)):
            if p is not None and p.is_file():
                return p
        return None

    def thumb(self, item: Item, done):
        """done(picture bytes or None): the kept picture, or fetched once and kept."""
        p = self.kept_thumb(item)
        if p is not None:
            try:
                done(p.read_bytes())
                return
            except OSError:
                pass
        if not item.thumb_url:
            done(None)
            return

        def got(data, _offline):
            if data is not None and 0 < len(data) <= MAX_THUMB:
                if not self.stream_only:
                    try:
                        _write_atomic(self._thumb_path(item), bytes(data))
                    except OSError:
                        pass
                done(bytes(data))
            else:
                done(None)

        self.fetcher.get(item.thumb_url, got)

    def keep_thumb(self, item: Item, png: bytes):
        """Keep a picture made here (a model file drawn once it was read)."""
        try:
            _write_atomic(self._thumb_path(item), bytes(png))
        except OSError:
            pass

    def has_thumb(self, item: Item) -> bool:
        return bool(item.thumb_url) or self._thumb_path(item).is_file() or bool(item.thumb_path)

    # ------------------------------------------------------------------ downloading a Poly Haven model
    def _ph_folder(self, item: Item) -> Path:
        return self.folder / "polyhaven" / item.ident

    def downloaded(self, item: Item) -> Path | None:
        """The model file on this PC: a downloaded Poly Haven model's .gltf, a saved or brought-in file."""
        if item.source == "polyhaven":
            folder = self._ph_folder(item)
            try:
                main = json.loads((folder / "done.json").read_text(encoding="utf-8"))["main"]
            except (OSError, ValueError, KeyError, TypeError):
                return None
            p = folder / str(main)
            return p if _REL.match(str(main)) and p.is_file() else None
        if item.path and Path(item.path).is_file():
            return Path(item.path)
        return None

    def fetch(self, item: Item, done):
        """done(path, status): the model file, downloaded once (status "ok"), or None with status "offline" /
        "failed: <why>". A Poly Haven model's files are all checked against its MD5 sums before they are kept."""
        have = self.downloaded(item)
        if have is not None:
            done(have, "ok")
            return
        if item.source != "polyhaven":
            done(None, f"failed: {item.name} is no longer on this PC")
            return
        if item.key in self._busy:  # already coming: tell this caller too
            self._busy[item.key].append(done)
            return
        self._busy[item.key] = [done]

        def finish(path, status):
            for cb in self._busy.pop(item.key, []):
                cb(path, status)

        def got_list(data, offline):
            if data is None:
                finish(None, "offline" if offline else "failed: Poly Haven did not answer")
                return
            try:
                plan = ph_plan(data)
            except ValueError as e:
                finish(None, f"failed: {e}")
                return
            got_files: dict = {}
            state = {"left": len(plan), "failed": None}

            def got_file(d: Download, blob, off):
                if state["failed"] is not None:
                    return
                if blob is None:
                    state["failed"] = "offline" if off else f"failed: {d.rel} could not be downloaded"
                elif not md5_ok(blob, d.md5):
                    state["failed"] = f"failed: {d.rel} changed on the way (its check sum is wrong)"
                if state["failed"] is not None:
                    finish(None, state["failed"])
                    return
                got_files[d.rel] = bytes(blob)
                state["left"] -= 1
                if state["left"] == 0:
                    finish(*self._keep_ph(item, plan, got_files))

            for d in plan:
                self.fetcher.get(d.url, lambda blob, off, d=d: got_file(d, blob, off))

        self.api_get(ph_files_url(item.ident), got_list)

    def _keep_ph(self, item: Item, plan: list, files: dict):
        folder = self._ph_folder(item)
        part = folder.with_name(folder.name + ".part")
        try:
            shutil.rmtree(part, ignore_errors=True)
            for d in plan:
                target = part.joinpath(*d.rel.split("/"))
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(files[d.rel])
            info = {"main": plan[0].rel, "name": item.name, "author": item.author, "page": item.page,
                    "licence": "CC0", "fetched": self.now()}
            (part / "done.json").write_text(json.dumps(info), encoding="utf-8")
            shutil.rmtree(folder, ignore_errors=True)
            part.replace(folder)
        except OSError as e:
            shutil.rmtree(part, ignore_errors=True)
            return None, f"failed: it could not be kept on this PC ({e})"
        return folder / plan[0].rel, "ok"

    def remove(self, item: Item) -> bool:
        """Take a downloaded, saved or brought-in model off this PC (Poly Haven models stay in the list)."""
        try:
            if item.source == "polyhaven":
                shutil.rmtree(self._ph_folder(item), ignore_errors=True)
            elif item.source in ("mine", "files") and item.path:
                Path(item.path).unlink(missing_ok=True)
                if item.source == "files":
                    _sidecar(Path(item.path)).unlink(missing_ok=True)
            else:
                return False
            self._thumb_path(item).unlink(missing_ok=True)
        except OSError:
            return False
        return True

    # ------------------------------------------------------------------ My warehouse
    def _mine_folder(self) -> Path:
        return self.folder / "mine"

    def mine(self) -> list[Item]:
        """The models the user saved (component presets), newest first."""
        folder = self._mine_folder()
        found = self._listed(folder.glob("*.ptpreset") if folder.is_dir() else ())
        found.sort(key=lambda r: -r[1][0])
        return [it for it in (self._seen_item(p, stamp, self._mine_item) for p, stamp in found) if it is not None]

    def _mine_item(self, p: Path) -> Item | None:
        try:
            with zipfile.ZipFile(p) as z:
                meta = json.loads(z.read("preset.json").decode("utf-8"))
        except (OSError, KeyError, ValueError, zipfile.BadZipFile):
            return None
        if not isinstance(meta, dict):
            return None
        comp = meta.get("component") if isinstance(meta.get("component"), dict) else {}
        size = comp.get("size") if isinstance(comp.get("size"), list) else []
        counts = comp.get("counts") if isinstance(comp.get("counts"), dict) else {}
        return Item(key=f"mine:{p.name}", source="mine", name=str(meta.get("name") or p.stem)[:80],
                    category=str(meta.get("category", ""))[:40],
                    tags=[str(t) for t in meta.get("tags", []) if isinstance(t, str)][:10],
                    author=str(meta.get("author", ""))[:40], description=str(meta.get("description", ""))[:600],
                    path=str(p), size_m=tuple(round(_num(s), 3) for s in size[:3]),
                    triangles=int(_num(counts.get("triangles"))))

    @staticmethod
    def _listed(paths) -> list:
        """(path, (modified, size)) of the files among *paths* (gone ones left out)."""
        out = []
        for p in paths:
            try:
                st = p.stat()
            except OSError:
                continue
            out.append((p, (st.st_mtime, st.st_size)))
        return out

    def _seen_item(self, p: Path, stamp: tuple, make):
        """*make*(p), kept until the file (or its note beside it) changes."""
        key = str(p)
        kept = self._seen.get(key)
        if kept is not None and kept[0] == stamp:
            return kept[1]
        it = make(p)
        self._seen[key] = (stamp, it)
        return it

    def mine_thumb(self, item: Item) -> bytes | None:
        try:
            with zipfile.ZipFile(item.path) as z:
                return z.read("thumb.png")
        except (OSError, KeyError, zipfile.BadZipFile):
            return None

    def save_mine(self, name: str, data: bytes) -> Path:
        """Keep preset *data* in My warehouse as <name>.ptpreset (a free name: "Kiosk (2)")."""
        folder = self._mine_folder()
        base = safe_name(name, "My model")
        path, n = folder / f"{base}.ptpreset", 2
        while path.exists():
            path, n = folder / f"{base} ({n}).ptpreset", n + 1
        _write_atomic(path, bytes(data))
        return path

    # ------------------------------------------------------------------ files brought in / downloaded
    def _files_folder(self) -> Path:
        return self.folder / "files"

    def add_file(self, path, origin: str = "a file", name: str | None = None) -> Item:
        """Keep a copy of model file *path* in the warehouse (Downloaded) and return its item. ValueError when it
        is not a model file this app reads, or too big."""
        path = Path(path)
        ext = path.suffix.lower()
        if ext == ".gltf":
            raise ValueError(f"{path.name} needs the files beside it: bring in the .glb, or a .zip of its folder.")
        if ext not in WATCH_EXTS and ext not in _model_exts():
            raise ValueError(f"{path.name}: {ext or 'this'} files are not 3D models this app reads.")
        try:
            size = path.stat().st_size
        except OSError as e:
            raise ValueError(f"{path.name} can't be read: {e}") from e
        if size > MAX_FILE:
            raise ValueError(f"{path.name} is too big ({size / 2 ** 20:.0f} MB; at most 500 MB).")
        title = (name or path.stem).replace("_", " ").strip() or "Model"
        folder = self._files_folder()
        stem, n = safe_name(path.stem), 2
        target = folder / f"{stem}{ext}"
        while target.exists():
            same = False
            try:
                same = target.stat().st_size == size and _sha1(target) == _sha1(path)
            except OSError:
                pass
            if same:  # the same file again: one item
                break
            target, n = folder / f"{stem} ({n}){ext}", n + 1
        try:
            folder.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                part = target.with_name(target.name + ".part")
                shutil.copyfile(path, part)
                part.replace(target)
            info = {"name": title[:80], "origin": origin, "added": self.now(), "from": path.name}
            _sidecar(target).write_text(json.dumps(info), encoding="utf-8")
        except OSError as e:
            raise ValueError(f"{path.name} could not be kept in the warehouse: {e}") from e
        return self._file_item(target)

    def _file_item(self, p: Path) -> Item:
        try:
            info = json.loads(_sidecar(p).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            info = {}
        info = info if isinstance(info, dict) else {}
        origin = str(info.get("origin", "a file"))
        return Item(key=f"file:{p.name}", source="files", name=str(info.get("name") or p.stem)[:80],
                    category=p.suffix[1:].upper(), origin=origin, path=str(p),
                    page=SKETCHUP_SITE if origin == SKETCHUP else "",
                    tags=["sketchup", "3d warehouse"] if origin == SKETCHUP else [])

    def files(self) -> list[Item]:
        folder = self._files_folder()
        if not folder.is_dir():
            return []
        exts = set(WATCH_EXTS) | _model_exts()
        found = self._listed(p for p in folder.iterdir() if p.suffix.lower() in exts)
        found.sort(key=lambda r: -r[1][0])
        out = []
        for p, stamp in found:
            note = self._listed([_sidecar(p)])
            out.append(self._seen_item(p, stamp + (note[0][1] if note else ()), self._file_item))
        return out

    def library_files(self) -> list[Item]:
        """Model files in the Model library folder (and its sub-folders); the folder is looked at again at most every
        LIBRARY_AGE seconds (forget() looks now)."""
        if self.library is None:
            return []
        when, items = self._library
        if 0 <= self.now() - when < LIBRARY_AGE:
            return list(items)
        items = []
        if self.library.is_dir():
            exts = set(WATCH_EXTS) | _model_exts()
            found = sorted((p for p in self.library.glob("**/*") if p.suffix.lower() in exts and p.is_file()),
                           key=lambda p: p.stem.casefold())
            items = [Item(key=f"folder:{p.relative_to(self.library).as_posix()}", source="folder",
                          name=p.stem.replace("_", " "), category=p.suffix[1:].upper(), path=str(p)) for p in found]
        self._library = (self.now(), items)
        return list(items)

    def forget(self):
        """Look at the folders again next time (Refresh, a file put in the Model library)."""
        self._seen.clear()
        self._library = (-1.0, [])

    # ------------------------------------------------------------------ everything
    def design_items(self) -> list[Item]:
        from . import designs as ds

        if getattr(self, "_designs", None) is None:
            self._designs = self._design_list(ds)
        return list(self._designs)

    @staticmethod
    def _design_list(ds) -> list[Item]:
        return [Item(key=f"design:{d.key}", source="designs", name=d.name, category=d.category,
                     description=d.tip, tags=[d.category.casefold(), "design"]) for d in ds.DESIGNS]

    def items(self, sources=None) -> list[Item]:
        """Every item of *sources* (None: all) this PC knows (Poly Haven as last fetched)."""
        want = set(SOURCES if sources is None else sources)
        out = []
        for src, get in (("mine", self.mine), ("files", self.files), ("folder", self.library_files),
                         ("designs", self.design_items), ("polyhaven", self.polyhaven_items)):
            if src in want:
                out += get()
        return out

    def find(self, key: str) -> Item | None:
        return next((it for it in self.items() if it.key == key), None)


def _sidecar(p: Path) -> Path:
    """The note kept beside a brought-in file (its name, where it came from)."""
    return p.with_name(p.name + ".json")


def _model_exts() -> set:
    from .loaders import MODEL_EXTS, OWN_EXTS

    return MODEL_EXTS | OWN_EXTS


def _sha1(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def item_dict(item: Item) -> dict:
    return asdict(item)
