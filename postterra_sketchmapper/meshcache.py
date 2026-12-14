"""Prepared arrays kept on disk, so a big project or geodatabase opens faster the next time (the "speed" switch).

Two things are kept, under ``app_data_dir()/"mesh_cache"/<key>/``:

* what reading a File Geodatabase's files gives (gdb_import.read_layers: shapes, attributes, pictures). Placing it in
  the design is done afresh every time, so the design, the height asked for and the warnings are as without the cache.
* a project's decoded pictures, keyed by the picture file's own bytes: a plain ``.npy`` with a checksum after it
  (a new .npz is slower to read the first time, about twice on the owner's PC, and no faster after).

Nothing here ever stops a file from opening: a missing, damaged or unwritable cache only means reading it again.
Arrays are read with allow_pickle=False: a cache file never runs code.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import tempfile
import time
import zlib
from pathlib import Path

import numpy as np

from . import features

CAP = 2 * 1024**3  # bytes on disk; past this the least recently used keys are removed
MIN_PICTURE = 64 * 1024  # picture files smaller than this decode quickly enough without a cache
# the files whose code decides what a geodatabase's layers come out as, and the packages that read it for them
_SOURCES = ("meshcache.py", "gdb_import.py", "gdb_textures.py", "modeling.py")
_PACKAGES = ("pyogrio", "shapely", "pillow", "numpy")
_STALE_TEMP = 3600.0  # seconds after which a half-written file left by a stopped process is removed
_build = None


def _on() -> bool:
    return features.enabled("speed")


def folder() -> Path:
    from .ui.store import app_data_dir

    return app_data_dir() / "mesh_cache"


def build() -> str:
    """Of the code that prepares a geodatabase's layers (the .py files, or an installed copy's .pyc files). Not the
    app's build: a live update that leaves this code alone keeps the cache."""
    global _build
    if _build is None:
        from importlib import metadata

        from .sourcehash import code_bytes

        here = Path(__file__).resolve().parent
        h = hashlib.sha1()
        for name in _SOURCES:
            path = here / name
            h.update(code_bytes(path if path.is_file() else path.with_suffix(".pyc")))
        for name in _PACKAGES:
            try:
                h.update(f"{name} {metadata.version(name)};".encode())
            except metadata.PackageNotFoundError:
                pass
        _build = h.hexdigest()
    return _build


def _digest(*texts) -> str:
    return hashlib.sha1("\n".join(str(t) for t in texts).encode("utf-8", "surrogatepass")).hexdigest()


def key(path) -> str:
    """Of a file's (or a folder's files') path, size and time, and :func:`build`. Raises OSError for no such path.

    A folder's ``*.lock`` files are left out: ArcGIS makes them while it has a geodatabase open."""
    path = Path(path).resolve()
    if path.is_dir():
        with os.scandir(path) as it:
            found = sorted((e for e in it if e.is_file() and not e.name.lower().endswith(".lock")),
                           key=lambda e: e.name)
        stats = [(e.name, os.stat(e.path)) for e in found]  # not e.stat(): Windows' listing can be behind
    else:
        stats = [(path.name, path.stat())]
    return _digest(path, build(), *(f"{n}:{s.st_size}:{s.st_mtime_ns}" for n, s in stats))


def content_key(data: bytes) -> str:
    """Of a picture file's own bytes and the code that decodes it: right wherever the file is, never out of date."""
    import PIL

    from . import project

    code = project._png_array.__code__  # only this function: project.py itself changes with most updates
    return _digest(hashlib.sha1(data).hexdigest(), len(data), code.co_code.hex(), code.co_names, code.co_consts,
                   PIL.__version__)


def load(key: str, name: str) -> dict | None:
    """The arrays kept under *key* and *name*; None when there are none or they can't be read."""

    def read(path):
        with np.load(path, allow_pickle=False) as npz:  # the zip inside checks every array's CRC
            return {k: npz[k] for k in npz.files}

    return _read(key, f"{name}.npz", read)


def store(key: str, name: str, arrays: dict) -> None:
    """Keep *arrays* under *key* and *name*. Never raises."""
    # uncompressed; numbers only, so nothing is pickled
    _write(key, f"{name}.npz", sum(a.nbytes for a in arrays.values()), lambda f: np.savez(f, **arrays))


def _read(key: str, file: str, read):
    if not _on():
        return None
    try:
        where = folder() / key
        found = read(where / file)
    except Exception:  # missing, cut short, damaged, unreadable
        return None
    with contextlib.suppress(OSError):
        os.utime(where)  # used now
    return found


def _write(key: str, file: str, size: int, write) -> None:
    """*write(open file)* into *key*'s *file*, whole or not at all. Never raises."""
    if not _on():
        return
    temp = None
    try:
        if size > CAP:
            return
        root = folder()
        where = root / key
        where.mkdir(parents=True, exist_ok=True)
        fd, temp = tempfile.mkstemp(suffix=".tmp", dir=where)
        with os.fdopen(fd, "wb") as f:
            write(f)
        os.replace(temp, where / file)
        temp = None
        os.utime(where)
        _prune(root, keep=key)
    except Exception:  # a read-only or full disk: opening goes on without a cache
        pass
    finally:
        if temp is not None:
            with contextlib.suppress(OSError):
                os.remove(temp)


def _prune(root: Path, keep: str) -> None:
    """Remove the least recently used keys until the folder is within CAP, and old half-written files."""
    keys, total = [], 0
    for where in root.iterdir():
        if not where.is_dir():
            continue
        size = 0
        for file in where.iterdir():
            st = file.stat()
            if file.suffix == ".tmp" and time.time() - st.st_mtime > _STALE_TEMP:
                with contextlib.suppress(OSError):
                    file.unlink()
                continue
            size += st.st_size
        keys.append((where.stat().st_mtime_ns, where.name, where, size))
        total += size
    for _used, name, where, size in sorted(keys):
        if total <= CAP:
            break
        if name == keep:
            continue
        shutil.rmtree(where, ignore_errors=True)
        total -= size


# --------------------------------------------------------------------------- a project's pictures
def _checksum(img: np.ndarray) -> bytes:
    return zlib.crc32(img).to_bytes(4, "little")


def _read_picture(path) -> np.ndarray:
    with open(path, "rb") as f:
        img = np.lib.format.read_array(f, allow_pickle=False)
        if f.read() != _checksum(img):
            raise ValueError("damaged")
    return img


def picture(data: bytes, decode) -> np.ndarray:
    """``decode(data)``, the decoded picture kept for the next time."""
    if not _on() or len(data) < MIN_PICTURE:
        return decode(data)
    k = content_key(data)
    kept = _read(k, "picture.npy", _read_picture)
    if kept is not None:
        return kept
    img = decode(data)

    def write(f):
        whole = np.ascontiguousarray(img)
        np.lib.format.write_array(f, whole, allow_pickle=False)
        f.write(_checksum(whole))

    _write(k, "picture.npy", img.nbytes, write)
    return img


# --------------------------------------------------------------------------- a geodatabase's layers
def gdb_layers(path) -> list:
    """``gdb_import.read_layers`` of what *path* names (see ``gdb_import.opened``), from the cache when its files are
    as they were."""
    from . import gdb_import

    if not _on():
        with gdb_import.opened(path) as where:
            return gdb_import.read_layers(where)
    p = Path(path)

    def known(source):
        try:
            k = key(source)
        except OSError:
            return None, None
        kept = load(k, "layers")
        return k, None if kept is None else _unpack_layers(kept)

    k = None
    zipped = p.suffix.lower() == ".zip" and p.is_file() and gdb_import.gdb_of(p) is None
    if zipped:  # keyed by the zip itself, so a hit does not unpack it
        k, layers = known(p)
        if layers is not None:
            return layers
    with gdb_import.opened(path) as where:
        if not zipped:
            k, layers = known(where)
            if layers is not None:
                return layers
        layers = gdb_import.read_layers(where)
    if k is not None and not any(lay.error or lay.partial for lay in layers):  # a failure may not happen again
        try:
            arrays = _pack_layers(layers)
        except Exception:  # something this cache can't hold exactly: not kept
            return layers
        store(k, "layers", arrays)
    return layers


def _attr(value):
    """A field value as JSON that the importer reads the same way (gdb_import._number and _word)."""
    if value is None or isinstance(value, str):
        return value if value is None else str(value)
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)) and not isinstance(value, np.timedelta64):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    try:
        float(value)
    except (TypeError, ValueError):
        return None  # a date and the like: neither a number nor a word to the importer
    raise TypeError(f"a field value of type {type(value).__name__}")


def _exact(a, dtype, tail) -> np.ndarray:
    if not isinstance(a, np.ndarray) or a.dtype != dtype or a.shape[1:] != tail:
        raise TypeError("an array of another kind")
    return a


def _join(pieces: list, dtype, tail) -> np.ndarray:
    return np.concatenate(pieces) if pieces else np.zeros((0, *tail), dtype)


def _pack_layers(layers) -> dict:
    rings, tris, uvs, looks, images, image_ids = [], [], [], [], [], {}

    def image_index(img) -> int:  # one picture shared by many shapes stays one picture
        if img is None:
            return -1
        if id(img) not in image_ids:
            image_ids[id(img)] = len(images)
            images.append(img)
        return image_ids[id(img)]

    rows = []
    for lay in layers:
        feats = []
        for f in lay.features:
            sh, p = f.shapes, f.painted
            polys = []
            for poly in sh.polys:
                polys.append([len(r) for r in poly])
                rings.extend(_exact(r, np.float64, (3,)) for r in poly)
            paint = None
            if p is not None:
                if sh.polys or len(sh.tris) != 1 or sh.tris[0] is not p.tris or len(p.uv) != len(p.tris) \
                        or len(p.look) != len(p.tris):
                    raise TypeError("a painted shape of another layout")
                paint = [[None if lk.color is None else list(lk.color), image_index(lk.image)] for lk in p.looks]
                uvs.append(_exact(p.uv, np.float64, (3, 2)))
                looks.append(_exact(p.look, np.int64, ()))
            counts = []
            for t in sh.tris:
                counts.append(len(t))
                tris.append(_exact(t, np.float64, (3, 3)))
            feats.append([int(f.fid), {str(n): _attr(v) for n, v in f.attrs.items()}, polys, counts,
                          sh.lines, sh.points, sh.solid, paint])
        rows.append({"name": lay.name, "crs": lay.crs, "geometry": lay.geometry, "broken": lay.broken,
                     "unpainted": lay.unpainted, "features": feats})
    arrays = {"meta": np.frombuffer(json.dumps(rows).encode("utf-8"), np.uint8),
              "rings": _join(rings, np.float64, (3,)), "tris": _join(tris, np.float64, (3, 3)),
              "uv": _join(uvs, np.float64, (3, 2)), "look": _join(looks, np.int64, ())}
    arrays.update((f"image{i}", img) for i, img in enumerate(images))
    return arrays


def _unpack_layers(arrays: dict) -> list | None:
    """The layers as read_layers gave them; None when the arrays don't add up."""
    from .gdb_import import Feature, GdbLayer, Shapes
    from .gdb_textures import Look, Painted

    try:
        rings, tris, uv, look = arrays["rings"], arrays["tris"], arrays["uv"], arrays["look"]
        at = {"rings": 0, "tris": 0, "paint": 0}

        def take(a, what, n):
            i = at[what]
            if n < 0 or i + n > len(a):
                raise ValueError("too short")
            at[what] = i + n
            return a[i:i + n]

        out = []
        for row in json.loads(arrays["meta"].tobytes().decode("utf-8")):
            lay = GdbLayer(row["name"], row["crs"], row["geometry"], broken=row["broken"],
                           unpainted=row["unpainted"])
            for fid, attrs, polys, counts, lines, points, solid, paint in row["features"]:
                sh = Shapes()
                sh.polys = [[take(rings, "rings", n) for n in poly] for poly in polys]
                sh.tris = [take(tris, "tris", n) for n in counts]
                sh.lines, sh.points, sh.solid = lines, points, solid
                painted = None
                if paint is not None:
                    n, i = len(sh.tris[0]), at["paint"]
                    if i + n > len(uv) or i + n > len(look):
                        raise ValueError("too short")
                    at["paint"] = i + n
                    painted = Painted(tris=sh.tris[0], uv=uv[i:i + n], look=look[i:i + n],
                                      looks=[Look(None if c is None else tuple(c),
                                                  None if m < 0 else arrays[f"image{m}"]) for c, m in paint])
                lay.features.append(Feature(fid, attrs, sh, painted))
            out.append(lay)
        if (at["rings"], at["tris"], at["paint"], at["paint"]) != (len(rings), len(tris), len(uv), len(look)):
            raise ValueError("too long")
        return out
    except Exception:
        return None
