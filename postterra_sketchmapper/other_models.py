"""Other programs' 3D files that our own readers open (loaders.load_mesh and the import menus use this list), and what
those readers share. No Qt, no packages. Every reader gives metres with Z up and says in ``note`` what it left out.

The files come from strangers: sizes are bounded, nothing in them is run, and a picture a file names is only looked for
beside that file (never at a full path or on a network address the file gives)."""
from __future__ import annotations

import io
from collections import Counter
from pathlib import Path, PurePosixPath

import numpy as np

IFC_EXTS = (".ifc", ".ifczip")
EXTS = {*IFC_EXTS, ".fbx", ".3ds", ".usda", ".usdz", ".usd", ".usdc"}
NO_UNIT = {".3ds"}  # files that don't say their unit: the Units choice of the import panel counts
MAX_TRIANGLES = 30_000_000
MAX_PIXELS = 120_000_000
MAX_SIDE = 8192  # bigger pictures are made smaller
PICTURES = (".png", ".jpg", ".jpeg", ".bmp", ".tga", ".tif", ".tiff", ".webp", ".gif", ".dds")


class NotReadable(RuntimeError):
    """The file can't be read: the words say why."""


def read(path):
    """The file as one loaders.MeshModel, in metres, Z up. NotReadable, in plain words, when it can't be read."""
    ext = Path(path).suffix.lower()
    try:
        if ext in IFC_EXTS:
            from .ifc_import import as_mesh as reader
        elif ext == ".fbx":
            from .fbx_import import read_fbx as reader
        elif ext == ".3ds":
            from .tds_import import read_3ds as reader
        else:
            from .usd_import import read_usd as reader
        return reader(path)
    except NotReadable:
        raise
    except ValueError as e:
        raise NotReadable(str(e) or "it is damaged") from e
    except (MemoryError, RecursionError) as e:
        raise NotReadable("it is too big to read") from e
    except (TypeError, LookupError, ArithmeticError, AttributeError, EOFError, np.linalg.LinAlgError) as e:
        raise NotReadable("it is damaged") from e


def note_of(left: Counter) -> str:
    """"Left out: 2 curves, 1 picture that was not found" ("" when nothing was)."""
    from .ifc_import import many_words

    return "Left out: " + ", ".join(f"{n:,} {many_words(w, n)}" for w, n in left.most_common()) if left else ""


def decode_picture(data: bytes):
    """A picture file's bytes as (H, W, 3 | 4) uint8; None when it is no picture."""
    from PIL import Image

    try:
        with Image.open(io.BytesIO(data)) as im:
            if im.width * im.height > MAX_PIXELS or min(im.size) < 1:
                return None
            if max(im.size) > MAX_SIDE:
                im.thumbnail((MAX_SIDE, MAX_SIDE))
            clear = im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info
            a = np.array(im.convert("RGBA" if clear else "RGB"))
    except Exception:  # Pillow raises many kinds for damaged pictures
        return None
    if a.shape[2] == 4 and a[..., 3].min() == 255:
        a = a[..., :3]
    return np.ascontiguousarray(a)


def picture_beside(folder: Path, name: str, also=()):
    """The picture a file in *folder* calls *name*: by its own name in that folder, in "textures" and the like and in
    the folders *also*, or where a relative path leads inside that folder. None when it isn't there."""
    clean = str(name or "").replace("\\", "/").strip()
    parts = [p for p in PurePosixPath(clean).parts if p not in ("/", ".", "..") and ":" not in p]
    if not parts or not parts[-1].lower().endswith(PICTURES):
        return None
    tries = [folder / parts[-1]]
    if len(parts) > 1 and not clean.startswith("/") and ":" not in clean:
        tries.append(folder.joinpath(*parts))
    tries += [folder / d / parts[-1] for d in (*also, "textures", "Textures", "texture", "maps", "images")]
    for p in tries:
        try:
            if p.is_file() and p.stat().st_size < 300_000_000:
                got = decode_picture(p.read_bytes())
                if got is not None:
                    return got
        except OSError:
            continue
    return None


class Gather:
    """The meshes of a file joined by look: one loaders.MeshPart for each picture or colour."""

    def __init__(self):
        self.by: dict = {}  # look -> [name, image, colour, [V], [F], [uv], corners so far]
        self.triangles = 0

    def add(self, V, F, uv=None, image=None, colour=None, name: str = "") -> None:
        F = np.asarray(F, np.int64).reshape(-1, 3)
        V = np.asarray(V, float).reshape(-1, 3)
        if len(F):
            F = F[np.all((F >= 0) & (F < len(V)), axis=1)]
        if len(F):
            F = F[np.isfinite(V[F]).all(axis=(1, 2)) & (np.abs(V[F]) < 1e12).all(axis=(1, 2))]
        if not len(F):
            return
        self.triangles += len(F)
        if self.triangles > MAX_TRIANGLES:
            raise NotReadable(f"it has more than {MAX_TRIANGLES // 1_000_000} million triangles")
        if uv is None or len(uv) != len(V):
            uv = image = None
        if image is None:
            uv = None
        key = ("picture", id(image)) if image is not None else ("colour", colour)
        row = self.by.setdefault(key, [name, image, None if image is not None else colour, [], [], [], 0])
        used, inv = np.unique(F, return_inverse=True)
        row[3].append(V[used])
        row[4].append(inv.reshape(-1, 3) + row[6])
        if uv is not None:
            row[5].append(np.nan_to_num(np.asarray(uv, float).reshape(-1, 2)[used], posinf=0.0, neginf=0.0))
        row[6] += len(used)

    def model(self, source, left: Counter | None = None, extra: str = ""):
        """The loaders.MeshModel, near 0, 0, 0 (NotReadable when there is nothing in it)."""
        from .loaders import MeshModel, MeshPart, _recentre_offset

        note = ". ".join(t for t in (extra, note_of(left or Counter())) if t)
        if not self.by:
            raise NotReadable("it has no surfaces (triangles) to show" + (f". {note}" if note else ""))
        parts = [MeshPart(np.vstack(V), np.vstack(F).astype(np.int64), np.vstack(uv) if uv else None, image, colour,
                          name or f"part{k}") for k, (name, image, colour, V, F, uv, _n) in enumerate(self.by.values())]
        off = _recentre_offset(np.vstack([p.vertices for p in parts]))
        for p in parts:
            p.vertices = p.vertices - off
        return MeshModel(parts=parts, offset=off, source=str(source), note=note)


def split_corners(points, uv) -> tuple:
    """For triangles whose corners (points: vertex number each, uv: (n, 2) each) don't share picture places: (vertex
    number of each new corner, uv of each, new corner of each old one)."""
    key = np.column_stack([np.asarray(points, float), np.round(np.asarray(uv, float), 6)])
    rows, inv = np.unique(key, axis=0, return_inverse=True)
    return rows[:, 0].astype(np.int64), rows[:, 1:], np.asarray(inv).reshape(-1)


def colour_of(rgb) -> tuple | None:
    """0..1 numbers as an RGB 0..255 colour."""
    try:
        c = [float(x) for x in list(rgb)[:3]]
    except (TypeError, ValueError):
        return None
    if len(c) != 3 or not all(np.isfinite(c)):
        return None
    return tuple(int(round(255 * min(1.0, max(0.0, x)))) for x in c)
