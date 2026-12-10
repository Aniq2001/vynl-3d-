"""Skyline 3DML (.3dml): TerraExplorer's 3D mesh layer, saved and opened through Skyline's own converter.

3DML is Skyline's closed format: an SQLite file whose meshes are Skyline's own coded blobs. Nothing here reads or
writes those. Skyline's converter, SLMeshConverter.exe (part of TerraExplorer Pro, which needs a valid licence), does:

* Save (export_3dml): the design as 3D Tiles in a temporary folder (tileset.json and one .b3dm per surface), then
  ``SLMeshConverter -cmd convert -in tileset.json -out <file>.3dml -f 3dml``. A design placed in a projected grid (an
  EPSG code) gets ``<name>.prj`` beside the 3DML, so opening it puts it back in that grid (PostTerra CloudMapper writes
  and reads the same file).
* Open (read_3dml): ``SLMeshConverter -cmd convert -in <file>.3dml -out <temp>.slpk -f i3s -m 2``, then the scene layer
  package reader (slpk_import), which takes the most detailed level that fits its budget (4 M triangles): a big
  PhotoMesh model comes in at a coarser level and says so. The converter turns the whole model first (about 25 s a
  GB: 11 minutes for a 22 GB model) on the window's helper thread, so the window stays free. It needs about 1.25
  times the file's size free on the temporary folder's drive.

Learnt in PostTerra CloudMapper (November 2026), kept here:

* Only the ROOT tile may carry the east/north/up -> Earth-centred transform: Skyline turns glTF's y-up after a child
  tile's own transform, which put such tiles near the North Pole.
* Skyline drops vertex colours (and plain material colours), so each plain colour is painted into a small picture.
* Heights: the tiles are written on the ellipsoid (height above sea level + the EGM96 geoid, data/egm96_15.geoid);
  the converter takes the geoid off again, so the 3DML holds heights above sea level ("WGS 84 + EGM96"), as Skyline
  PhotoMesh's models do.
* Skyline rounds positions to about 1/40,000 of the model's size (1 mm on 40 m, 6 cm on 2.4 km).
* A converter left running when the app quits goes on as an orphan: stop_all() (at exit) stops them.
* When Skyline's licence has run out the converter says so in one message and then crashes (seen 10 Dec 2026):
  that is said in plain words (SkylineUnavailable).
"""
from __future__ import annotations

import atexit
import contextlib
import io
import json
import lzma
import math
import os
import re
import shutil
import sqlite3
import struct
import subprocess
import sys
import tempfile
import threading
from dataclasses import replace
from pathlib import Path

import numpy as np

EXE = "SLMeshConverter.exe"
CONVERTER_ENVS = ("POSTTERRA_SLMESHCONVERTER", "PT_SLMESHCONVERTER")  # a converter somewhere else (or none: tests)
GEOID_FILE = Path(__file__).with_name("data") / "egm96_15.geoid"
_A, _E2 = 6378137.0, 6.69437999014e-3  # WGS84
MISSING = ("3DML is Skyline's own format: saving and opening it needs Skyline TerraExplorer Pro on this computer "
           "(its converter, SLMeshConverter.exe), and it wasn't found. Install TerraExplorer Pro, or use SLPK or "
           "KMZ instead.")


class SkylineUnavailable(ValueError):
    """Skyline's converter can't be used here (not installed, or its licence has run out); the text says why."""


# ---------------------------------------------------------------- the converter
def find_converter() -> Path | None:
    """SLMeshConverter.exe: where POSTTERRA_SLMESHCONVERTER says (only there, when it is set), else in TerraExplorer
    Pro's folder under Program Files."""
    for name in CONVERTER_ENVS:
        given = os.environ.get(name, "").strip().strip('"')
        if given:
            return Path(given) if Path(given).is_file() else None
    roots = [os.environ.get(k) for k in ("ProgramW6432", "ProgramFiles", "ProgramFiles(x86)")]
    for root in dict.fromkeys(r for r in roots if r):
        base = Path(root) / "Skyline"
        for cand in [base / "TerraExplorer Pro" / EXE, *sorted(base.glob(f"*/{EXE}"))]:
            if cand.is_file():
                return cand
    return None


def converter_command() -> list | None:
    """How the converter is started, or None when there is none (tests put a stand-in here)."""
    exe = find_converter()
    return None if exe is None else [str(exe)]


def status() -> tuple:
    """(True, where it is) when Skyline's converter is here, else (False, what to do). It is not started: a licence
    that has run out shows only when it is used."""
    cmd = converter_command()
    return (False, MISSING) if not cmd else (True, f"Skyline's converter: {cmd[-1]}")


_running: set = set()
_lock = threading.Lock()


def running() -> bool:
    with _lock:
        return bool(_running)


def stop_all() -> None:
    """Stop every converter this app started (when it quits: a converter left behind runs on for minutes)."""
    with _lock:
        procs = list(_running)
    for p in procs:
        p.pt_stopped = True
        with contextlib.suppress(OSError):
            p.kill()


atexit.register(stop_all)


@contextlib.contextmanager
def _no_crash_boxes():
    """No Windows error box for the converter (it inherits this error mode): a crash is reported here instead."""
    if sys.platform != "win32":
        yield
        return
    import ctypes

    kernel = ctypes.windll.kernel32
    quiet = 0x0001 | 0x0002 | 0x8000  # SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX
    old = kernel.SetErrorMode(quiet)
    kernel.SetErrorMode(old | quiet)
    try:
        yield
    finally:
        kernel.SetErrorMode(old)


_MESSAGE = re.compile(r"\$\$PM__(.*?)__\$\$", re.S)
_PERCENT = re.compile(r"(\d+(?:\.\d+)?)%")


def _said(record: str) -> str:
    """The text of one of the converter's ``$$PM__ {json} __$$`` messages, its {0} {1}... filled in."""
    try:
        doc = json.loads(record)
        text = str(doc.get("Message", ""))
        for i, value in enumerate(doc.get("Params") or doc.get("params") or []):
            text = text.replace("{" + str(i) + "}", str(value))
    except (ValueError, AttributeError):
        m = re.search(r'"Message"\s*:\s*"([^"]*)"', record)
        text = m.group(1) if m else ""
    return re.sub(r"\s*[\r\n]+\s*", ", ", text).strip()


def run_converter(args, progress=None) -> list:
    """Run Skyline's converter with *args* (no window) and wait; *progress(percent)* hears how far it is. Returns
    what it said. Raises SkylineUnavailable when it isn't here or its licence has run out, ValueError when it fails
    or is stopped."""
    cmd = converter_command()
    if not cmd:
        raise SkylineUnavailable(MISSING)
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    with _no_crash_boxes():
        p = subprocess.Popen([*cmd, *[str(a) for a in args]], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, creationflags=flags)
    with _lock:
        _running.add(p)
    messages, text = [], ""
    try:
        while True:
            chunk = p.stdout.read1(65536) if hasattr(p.stdout, "read1") else p.stdout.read(65536)
            if not chunk:
                break
            text = (text + chunk.decode("mbcs" if sys.platform == "win32" else "utf-8", "replace"))[-(1 << 20):]
            while "__$$" in text:  # whole messages out of what came so far
                m = _MESSAGE.search(text)
                if not m:
                    break
                said = _said(m.group(1))
                if said:
                    messages.append(said)
                text = text[m.end():]
            if progress is not None:
                found = _PERCENT.findall(text[-400:])
                if found:
                    progress(min(100.0, float(found[-1])))
        code = p.wait()
    finally:
        with _lock:
            _running.discard(p)
        p.stdout.close()
    if getattr(p, "pt_stopped", False):
        raise ValueError("Skyline's converter was stopped before it finished.")
    licence = next((m for m in messages if "licen" in m.lower()), None)
    if licence is not None:
        raise SkylineUnavailable(f"Skyline's licence for TerraExplorer Pro on this computer has expired or isn't "
                                 f"valid (Skyline says: {licence}), so its converter can't make or open 3DML files. "
                                 "Renew the licence in Skyline's License Manager, then try again.")
    if code != 0:
        shown = f"0x{code & 0xFFFFFFFF:08X}" if code < 0 or code > 255 else str(code)
        lines = [ln.strip() for ln in re.split(r"[\r\n]+", text) if ln.strip() and not ln.strip().startswith("[")]
        words = "; ".join(messages[-3:]) or " / ".join(lines[-3:])
        raise ValueError(f"Skyline's converter couldn't finish (code {shown})" + (f": {words[:400]}" if words else "."))
    return messages


# ---------------------------------------------------------------- the geoid (EGM96, 15' grid)
_geoid = None


def _geoid_grid():
    global _geoid
    if _geoid is None:
        b = GEOID_FILE.read_bytes()
        if b[:8] != b"PTGEOID2":
            raise ValueError(f"{GEOID_FILE.name} is not a geoid grid.")
        w, h = struct.unpack("<ii", b[8:16])
        lon0, lat0, dlon, dlat = struct.unpack("<4d", b[16:48])
        d2 = np.frombuffer(lzma.decompress(b[48:]), "<i2").reshape(h, w).astype(np.int32)  # (stored as 2nd differences)
        cm = np.cumsum(np.cumsum(d2, axis=0, dtype=np.int32), axis=1, dtype=np.int32)
        _geoid = (cm.astype(np.float64) / 100.0, lon0, lat0, dlon, dlat)
    return _geoid


def geoid_height(lat, lon):
    """EGM96's geoid above the WGS84 ellipsoid (metres) at *lat*, *lon* (degrees; numbers or arrays)."""
    grid, lon0, lat0, dlon, dlat = _geoid_grid()
    h, w = grid.shape
    la, lo = np.asarray(lat, float), np.asarray(lon, float)
    fx = np.mod((lo - lon0) / dlon, w)
    fy = np.clip((la - lat0) / dlat, 0.0, h - 1.0)
    x0 = np.minimum(fx.astype(np.int64), w - 1)
    y0 = np.minimum(fy.astype(np.int64), h - 2)
    x1 = (x0 + 1) % w  # longitude wraps round
    tx, ty = fx - x0, fy - y0
    v = (grid[y0, x0] * (1 - tx) * (1 - ty) + grid[y0, x1] * tx * (1 - ty)
         + grid[y0 + 1, x0] * (1 - tx) * ty + grid[y0 + 1, x1] * tx * ty)
    return float(v) if np.ndim(v) == 0 else v


# ---------------------------------------------------------------- the design as 3D Tiles
def _ecef(lon, lat, h) -> np.ndarray:
    lo, la = np.radians(lon), np.radians(lat)
    n = _A / np.sqrt(1 - _E2 * np.sin(la) ** 2)
    return np.stack([(n + h) * np.cos(la) * np.cos(lo), (n + h) * np.cos(la) * np.sin(lo),
                     (n * (1 - _E2) + h) * np.sin(la)], axis=-1)


def _png(img: np.ndarray) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(img), "RGBA" if img.shape[2] == 4 else "RGB").save(buf, "PNG")
    return buf.getvalue()


def _picture(o) -> tuple:
    """(picture bytes, PNG?, see-through?) of a textured surface; its see-through (opacity) put in the picture."""
    from .slpk import _encode_texture

    img = np.asarray(o.image, np.uint8)
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=2)
    if img.shape[2] == 2:
        img = np.concatenate([np.repeat(img[..., :1], 3, axis=2), img[..., 1:]], axis=2)
    opacity = float(o.opacity)
    if opacity < 1.0:
        alpha = img[..., 3].astype(float) if img.shape[2] == 4 else np.full(img.shape[:2], 255.0)
        img = np.dstack([img[..., :3], np.clip(alpha * opacity, 0, 255).astype(np.uint8)])
    data, fmt = _encode_texture(img)
    return data, fmt == "png", fmt == "png"


def _b3dm(pos: np.ndarray, uv: np.ndarray, picture: bytes, png: bool, blend: bool) -> bytes:
    """One tile: its triangles (glTF y-up, no index) as a glTF model with its picture, in a b3dm of no features."""
    n = len(pos)
    tri = pos.reshape(-1, 3, 3)
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    length = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = np.where(length > 1e-12, nrm / np.maximum(length, 1e-12), [0.0, 1.0, 0.0])
    blob, views = bytearray(), []

    def view(data: bytes) -> int:
        while len(blob) % 4:
            blob.append(0)
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)})
        blob.extend(data)
        return len(views) - 1

    p32 = pos.astype("<f4")
    accessors = [
        {"bufferView": view(p32.tobytes()), "componentType": 5126, "count": n, "type": "VEC3",
         "min": [float(x) for x in p32.min(0)], "max": [float(x) for x in p32.max(0)]},
        {"bufferView": view(np.repeat(nrm, 3, axis=0).astype("<f4").tobytes()), "componentType": 5126, "count": n,
         "type": "VEC3"},
        {"bufferView": view(uv.astype("<f4").tobytes()), "componentType": 5126, "count": n, "type": "VEC2"},
    ]
    image = view(picture)
    doc = {"asset": {"version": "2.0", "generator": "PostTerra SketchMapper"}, "scene": 0,
           "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
           "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "material": 0,
                                       "mode": 4}]}],
           "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0.0,
                                                   "roughnessFactor": 1.0},
                          "doubleSided": True, "alphaMode": "BLEND" if blend else "OPAQUE"}],
           "images": [{"bufferView": image, "mimeType": "image/png" if png else "image/jpeg"}],
           "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}],
           "textures": [{"source": 0, "sampler": 0}],
           "accessors": accessors, "bufferViews": views}
    while len(blob) % 4:
        blob.append(0)
    doc["buffers"] = [{"byteLength": len(blob)}]
    js = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    js += b" " * (-len(js) % 4)
    glb = (b"glTF" + struct.pack("<II", 2, 12 + 8 + len(js) + 8 + len(blob)) + struct.pack("<I", len(js)) + b"JSON"
           + js + struct.pack("<I", len(blob)) + b"BIN\x00" + bytes(blob))
    glb += b"\x00" * (-len(glb) % 8)
    table = b'{"BATCH_LENGTH":0}'
    table += b" " * (-(28 + len(table)) % 8)
    return (b"b3dm" + struct.pack("<6I", 1, 28 + len(table) + len(glb), len(table), 0, 0, 0) + table + glb)


def write_tiles(objects, frame, folder, title: str = "Design") -> int:
    """The surfaces *objects* (export.SceneObject, the design's metres) as 3D Tiles in *folder*: tileset.json and
    tiles/<n>.b3dm, placed on the Earth by the root tile alone (see the module's notes). Textured surfaces keep their
    pictures; plain ones of one colour share a tile whose picture is that colour. Returns how many tiles."""
    from .export import base_rgba

    folder = Path(folder)
    groups, order = {}, []  # key -> [(lonlat corners (3M, 3), uv (3M, 2))], picture, png, blend
    for k, o in enumerate(objects):
        v = np.asarray(o.vertices, float)
        f = np.asarray(o.faces, np.int64).reshape(-1, 3)
        if not len(f) or not len(v):
            continue
        f = f[np.all(np.isfinite(v[f]).reshape(len(f), -1), axis=1)]
        if not len(f):
            continue
        geo = frame.lonlat(v[f].reshape(-1, 3))
        n = geoid_height(geo[:, 1], geo[:, 0])
        geo[:, 2] += np.where(np.isfinite(n), n, 0.0)  # above sea level -> on the ellipsoid (each corner its own)
        textured = o.image is not None and o.uv is not None and np.asarray(o.image).size
        if textured:
            uv = np.asarray(o.uv, float)[f].reshape(-1, 2)
            key = ("picture", k)
            groups[key] = [[(geo, np.column_stack([uv[:, 0], 1.0 - uv[:, 1]]))], *_picture(o)]
        else:
            r, g, b, a = base_rgba(o)
            key = ("colour", r, g, b, a)
            if key not in groups:
                cell = np.zeros((4, 4, 4 if a < 255 else 3), np.uint8)
                cell[...] = (r, g, b, a)[:cell.shape[2]]
                groups[key] = [[], _png(cell), True, a < 255]
            groups[key][0].append((geo, np.full((len(geo), 2), 0.5)))  # the cell's middle
        if key not in order:
            order.append(key)
    if not order:
        raise ValueError("Nothing to export yet.")
    allg = np.vstack([geo for key in order for geo, _uv in groups[key][0]])
    lo, hi = allg.min(axis=0), allg.max(axis=0)
    mid = (lo + hi) / 2
    lon0, lat0, h0 = float(mid[0]), float(mid[1]), float(mid[2])
    lam, phi = math.radians(lon0), math.radians(lat0)
    east = np.array([-math.sin(lam), math.cos(lam), 0.0])
    north = np.array([-math.sin(phi) * math.cos(lam), -math.sin(phi) * math.sin(lam), math.cos(phi)])
    up = np.array([math.cos(phi) * math.cos(lam), math.cos(phi) * math.sin(lam), math.sin(phi)])
    origin = _ecef(lon0, lat0, h0)
    transform = [*east, 0.0, *north, 0.0, *up, 0.0, *origin, 1.0]  # (column-major)

    def region(a, b):
        return {"region": [math.radians(a[0] - 1e-6), math.radians(a[1] - 1e-6), math.radians(b[0] + 1e-6),
                           math.radians(b[1] + 1e-6), float(a[2] - 0.5), float(b[2] + 0.5)]}

    (folder / "tiles").mkdir(parents=True, exist_ok=True)
    children = []
    for i, key in enumerate(order):
        pieces, picture, png, blend = groups[key]
        geo = np.vstack([g for g, _uv in pieces])
        uv = np.vstack([t for _g, t in pieces])
        d = _ecef(geo[:, 0], geo[:, 1], geo[:, 2]) - origin
        e, nn, u = d @ east, d @ north, d @ up
        pos = np.column_stack([e, u, -nn])  # glTF's y up
        (folder / "tiles" / f"{i}.b3dm").write_bytes(_b3dm(pos, uv, picture, png, blend))
        children.append({"boundingVolume": region(geo.min(axis=0), geo.max(axis=0)), "geometricError": 0.0,
                         "content": {"uri": f"tiles/{i}.b3dm"}})
    size = max((hi[0] - lo[0]) * 111320.0 * math.cos(phi), (hi[1] - lo[1]) * 110574.0, hi[2] - lo[2], 1.0)
    epsg = getattr(getattr(frame, "location", None), "epsg", None)
    tileset = {"asset": {"version": "1.0", "generator": "PostTerra SketchMapper",
                         "extras": {"postterra": {"title": str(title), "epsg": epsg}}},
               "geometricError": size,
               "root": {"boundingVolume": region(lo, hi), "geometricError": size, "refine": "ADD",
                        "transform": [float(x) for x in transform], "children": children}}
    (folder / "tileset.json").write_text(json.dumps(tileset, indent=1), encoding="utf-8")
    return len(children)


# ---------------------------------------------------------------- save and open
def _grid_text(epsg) -> str:
    from .geo import _pyproj

    return _pyproj().CRS.from_epsg(int(epsg)).to_wkt("WKT1_GDAL")  # names its EPSG code (AUTHORITY)


def export_3dml(objects, frame, path, title: str = "Design") -> int:
    """Save *objects* (the design's surfaces) as a Skyline 3DML at *path* through Skyline's converter (see the
    module's notes); a design in a projected grid also gets ``<name>.prj``. Returns how many tiles went in."""
    path = Path(path)
    if not converter_command():
        raise SkylineUnavailable(MISSING)
    work = Path(tempfile.mkdtemp(prefix="pt_3dml_"))
    try:
        tiles = work / "tiles"
        count = write_tiles(objects, frame, tiles, title)
        out = work / "model.3dml"
        run_converter(["-cmd", "convert", "-in", tiles / "tileset.json", "-out", out, "-f", "3dml"])
        if not out.is_file() or out.stat().st_size == 0:
            raise ValueError("Skyline's converter made no 3DML (it said nothing wrong).")
        part = path.with_name(path.name + ".part")
        try:
            shutil.copyfile(out, part)
            os.replace(part, path)
        except OSError as e:
            with contextlib.suppress(OSError):
                part.unlink()
            raise ValueError(f"{path.name} could not be written ({e.strerror or e}). Is it open in TerraExplorer?") \
                from e
    finally:
        shutil.rmtree(work, ignore_errors=True)
    epsg = getattr(getattr(frame, "location", None), "epsg", None)
    grid = path.with_suffix(".prj")
    # the grid, for opening it again; a .prj already there with another grid is left alone (it may be a shapefile's):
    # opening still puts the model in the right place, in that grid
    if epsg and (not grid.exists() or (grid.is_file() and grid.stat().st_size == 0)):
        grid.write_text(_grid_text(epsg), encoding="utf-8")
    return count


def _projected_epsg(text) -> int | None:
    """The EPSG code of a projected grid in *text* (WKT, also compound 'grid + heights'), else None."""
    if not text or not str(text).strip():
        return None
    from .geo import _pyproj

    try:
        crs = _pyproj().CRS.from_user_input(str(text))
        if crs.is_compound:
            crs = crs.sub_crs_list[0]
        return int(crs.to_epsg()) if crs.is_projected and crs.to_epsg() else None
    except Exception:
        return None


def _own_wkt(path: Path) -> str | None:
    """The coordinate system a 3DML says it is in (its ThreeDML_Projects row), read without changing the file."""
    try:
        db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    except (sqlite3.Error, ValueError):
        return None
    try:
        for column in ("WKTFull", "Projection"):
            try:
                row = db.execute(f"SELECT {column} FROM ThreeDML_Projects LIMIT 1").fetchone()
            except sqlite3.Error:
                continue
            if row and row[0]:
                return str(row[0])
        return None
    finally:
        db.close()


def grid_of(path) -> int | None:
    """The projected grid (EPSG code) a 3DML's model belongs in: ``<name>.prj`` beside it (our saves'), else the one
    the 3DML says it is in (PhotoMesh's, e.g. UTM zone 49 + 5773); None: longitude / latitude."""
    path = Path(path)
    prj = path.with_suffix(".prj")
    if prj.is_file() and prj.stat().st_size < 65536:
        found = _projected_epsg(prj.read_text(encoding="utf-8", errors="replace"))
        if found:
            return found
    return _projected_epsg(_own_wkt(path))


def _for_3dml(text: str, package: str, name: str) -> str:
    """The package reader's words, said of the 3DML."""
    return (text.replace(package, name).replace("Cut out a smaller area in ArcGIS first",
                                                "Make a smaller 3DML in Skyline's tools first")
            .replace("In ArcGIS Pro, ", "").replace("The package", "The 3DML").replace("the package", "the 3DML")
            .replace("scene layer package", "3DML"))


def read_3dml(path, progress=None):
    """A Skyline 3DML's surfaces in real-world coordinates (slpk_import.SlpkData: wkid 4326 = longitude, latitude,
    metres above sea level; or the projected grid of grid_of), through Skyline's converter (see the module's notes).
    Slow for big files: call it on a helper thread."""
    from .slpk_import import read_slpk

    path = Path(path)
    if not path.is_file():
        raise ValueError(f"{path.name} was not found.")
    size = path.stat().st_size
    if size == 0:
        raise ValueError(f"{path.name} is empty.")
    if not converter_command():
        raise SkylineUnavailable(MISSING)
    temp = Path(tempfile.gettempdir())
    need = size + size // 4 + (1 << 30)
    free = shutil.disk_usage(temp).free
    if free < need:
        raise ValueError(f"Opening {path.name} needs about {need / 2 ** 30:.1f} GB free on drive {temp.anchor} for "
                         f"Skyline's converter (it turns the whole model first), and {free / 2 ** 30:.1f} GB are "
                         "free.")
    work = Path(tempfile.mkdtemp(prefix="pt_3dml_"))
    try:
        package = work / f"{path.stem}.slpk"
        run_converter(["-cmd", "convert", "-in", path.resolve(), "-out", package, "-f", "i3s", "-m", "2"], progress)
        if not package.is_file():
            raise ValueError(f"Skyline's converter made nothing of {path.name} (is it a 3DML?).")
        try:
            data = read_slpk(package)
        except ValueError as e:
            raise ValueError(_for_3dml(str(e), package.name, path.name)) from e
    finally:
        shutil.rmtree(work, ignore_errors=True)
    data.notes = [_for_3dml(n, package.name, path.name) for n in data.notes]
    data.name = path.stem
    grid = grid_of(path)
    if grid and data.wkid == 4326:
        from .geo import _pyproj

        pyproj = _pyproj()
        to_grid = pyproj.Transformer.from_crs(4326, grid, always_xy=True)
        parts = []
        for p in data.parts:
            v = np.asarray(p.vertices, float)
            x, y = to_grid.transform(v[:, 0], v[:, 1])
            parts.append(replace(p, vertices=np.column_stack([x, y, v[:, 2]])))
        data.parts, data.wkid = parts, grid
    return data
