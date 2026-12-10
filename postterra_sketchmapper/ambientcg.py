"""Free materials from ambientCG (https://ambientCG.com, CC0): search its public API v3, and take the colour map out
of a material's 1K download. The Materials panel lists them (ui/ambientcg_box.py); a picked one becomes the Paint
Bucket's material at its real-world size. Only the colour map is kept (<app data>/ambientcg/<id>.jpg); the download
(a zip of several maps, a few MB) is not. No Qt here."""
from __future__ import annotations

import io
import json
import re
import urllib.parse
import zipfile
from dataclasses import dataclass, field

import numpy as np

API = "https://ambientCG.com/api/v3/assets"
INCLUDE = "title,tags,dimensions,thumbnails,downloads"
DOWNLOAD = "1K-JPG"  # the smallest download: a 1024 px colour map is plenty for a wall
THUMB = "128-PNG"
MAX_SIDE = 2048
MAX_ZIP = 40 * 1024 * 1024  # a 1K download is ~10 MB; never take something far bigger
CREDIT = "Materials from ambientCG.com (CC0)"
_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_COLOR = re.compile(r"_Colou?r\.(jpe?g|png)$", re.IGNORECASE)


@dataclass
class Material:
    id: str
    title: str
    tags: list = field(default_factory=list)
    size_m: tuple = (1.5, 1.5                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      )  # the picture's width and height on a wall, metres
    thumb_url: str = ""
    zip_url: str = ""
    zip_size: int = 0


def search_url(q: str, offset: int = 0, limit: int = 60) -> str:
    """The v3 search for materials matching *q*, most popular first."""
    query = {"type": "material", "q": str(q).strip(), "include": INCLUDE, "sort": "popular", "limit": int(limit),
             "offset": int(offset)}
    return API + "?" + urllib.parse.urlencode(query)


def _metres(cm) -> float:
    try:
        v = float(cm)
    except (TypeError, ValueError):
        return 1.0
    return v / 100.0 if v > 0 else 1.0


def parse_assets(data: bytes) -> list[Material]:
    """The materials in a v3 answer that have a 1K download (anything odd is left out)."""
    try:
        doc = json.loads(bytes(data).decode("utf-8"))
    except (UnicodeDecodeError, ValueError, TypeError):
        return []
    rows = doc.get("assets") if isinstance(doc, dict) else None
    out = []
    for a in rows if isinstance(rows, list) else []:
        if not isinstance(a, dict) or not _ID.match(str(a.get("id", ""))):
            continue
        downloads = [d for d in a.get("downloads") or [] if isinstance(d, dict)]
        z = next((d for d in downloads if d.get("attributes") == DOWNLOAD and str(d.get("url", "")).startswith(
            "https://")), None)
        if z is None:
            continue
        dims = a.get("dimensions") if isinstance(a.get("dimensions"), dict) else {}
        thumbs = a.get("thumbnails") if isinstance(a.get("thumbnails"), dict) else {}
        thumb = str(thumbs.get(THUMB, ""))
        try:
            size = int(z.get("size", 0))
        except (TypeError, ValueError):
            size = 0
        out.append(Material(id=str(a["id"]), title=str(a.get("title") or a["id"])[:80],
                            tags=[str(t) for t in a.get("tags") or [] if isinstance(t, str)][:20],
                            size_m=(_metres(dims.get("width")), _metres(dims.get("height"))),
                            thumb_url=thumb if thumb.startswith("https://") else "", zip_url=str(z["url"]),
                            zip_size=size))
    return out


def color_bytes(data: bytes) -> bytes:
    """The colour map's file (JPG or PNG) inside a material's download; ValueError when there is none."""
    try:
        z = zipfile.ZipFile(io.BytesIO(bytes(data)))
    except (zipfile.BadZipFile, ValueError, OSError) as e:
        raise ValueError("the download is not a zip") from e
    with z:
        names = [i for i in z.infolist() if _COLOR.search(i.filename) and "/" not in i.filename.strip("/")
                 and i.file_size <= MAX_ZIP]
        if not names:
            raise ValueError("the download has no colour map")
        return z.read(min(names, key=lambda i: i.file_size))


def color_image(blob: bytes) -> np.ndarray:
    """RGB pixels of a colour map file, at most MAX_SIDE a side; ValueError otherwise."""
    from PIL import Image

    try:
        with Image.open(io.BytesIO(blob)) as im:
            if max(im.size) > MAX_SIDE:
                raise ValueError(f"the colour map is bigger than {MAX_SIDE} px")
            return np.asarray(im.convert("RGB"))
    except (OSError, Image.DecompressionBombError) as e:
        raise ValueError("the colour map can't be read") from e


def color_from_zip(data: bytes) -> np.ndarray:
    """The colour map in a material's download, as RGB pixels (ValueError when it has none or it is too big)."""
    return color_image(color_bytes(data))
