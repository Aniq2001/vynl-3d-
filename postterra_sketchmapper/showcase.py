"""Zero-AI 3D Property Showcase Cards, offline media helpers, and camera fly-to math.

All showcase data lives under ``prj.extra_doc["showcase"]`` as plain JSON-safe dicts
so ``.ptsm`` save/open round-trips preserve unit tables and embedded photos/floorplans
automatically without any external files or cloud services.
"""
from __future__ import annotations

import base64
import binascii
import io
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

SHOWCASE_DOC_KEY = "showcase"
SHOWCASE_VERSION = 1
SQM_TO_SQFT = 10.76391
FLOOR_HEIGHT_M = 3.2

VALID_STATUSES = ("Available", "Under Construction", "Reserved", "Sold", "Concept")
VALID_CURRENCIES = ("RM", "USD", "SGD", "AED", "EUR")
VALID_MEDIA_KINDS = ("photo", "floorplan")


def _clean_str(value: Any, default: str = "") -> str:
    if value is None:
        return default
    return str(value)


def _norm_kind(kind: Any) -> str:
    s = _clean_str(kind, "photo").strip().lower()
    return "floorplan" if s == "floorplan" else "photo"


@dataclass
class UnitSpec:
    """One selectable/displayable unit tier inside a building's showcase card."""

    label: str
    area_text: str = ""
    price_text: str = ""
    status: str = "Available"

    def to_dict(self) -> dict[str, str]:
        return {
            "label": _clean_str(self.label),
            "area_text": _clean_str(self.area_text),
            "price_text": _clean_str(self.price_text),
            "status": _clean_str(self.status, "Available") or "Available",
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "UnitSpec":
        if not isinstance(data, dict):
            return cls(label="")
        return cls(
            label=_clean_str(data.get("label", "")),
            area_text=_clean_str(data.get("area_text", "")),
            price_text=_clean_str(data.get("price_text", "")),
            status=_clean_str(data.get("status", "Available")) or "Available",
        )


@dataclass
class MediaItem:
    """One offline embedded photo or floor plan stored as base64 bytes."""

    title: str
    kind: str = "photo"  # "photo" or "floorplan"
    data_b64: str = ""
    mime: str = "image/jpeg"

    def __post_init__(self) -> None:
        self.title = _clean_str(self.title)
        self.kind = _norm_kind(self.kind)
        self.data_b64 = _clean_str(self.data_b64)
        self.mime = _clean_str(self.mime, "image/jpeg") or "image/jpeg"

    def to_dict(self) -> dict[str, str]:
        return {
            "title": self.title,
            "kind": self.kind,
            "data_b64": self.data_b64,
            "mime": self.mime,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MediaItem":
        if not isinstance(data, dict):
            return cls(title="")
        return cls(
            title=_clean_str(data.get("title", "")),
            kind=_norm_kind(data.get("kind", "photo")),
            data_b64=_clean_str(data.get("data_b64", "")),
            mime=_clean_str(data.get("mime", "image/jpeg")) or "image/jpeg",
        )


@dataclass
class BuildingCard:
    """Property showcase card attached to a single building ID."""

    bid: int
    title: str
    subtitle: str = ""
    year: str = ""
    status: str = "Available"
    currency: str = "RM"
    description: str = ""
    units: list[UnitSpec] = field(default_factory=list)
    media: list[MediaItem] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "bid": int(self.bid),
            "title": _clean_str(self.title),
            "subtitle": _clean_str(self.subtitle),
            "year": _clean_str(self.year),
            "status": _clean_str(self.status, "Available") or "Available",
            "currency": _clean_str(self.currency, "RM") or "RM",
            "description": _clean_str(self.description),
            "units": [u.to_dict() for u in self.units],
            "media": [m.to_dict() for m in self.media],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], bid: int | None = None) -> "BuildingCard":
        if not isinstance(data, dict):
            data = {}
        raw_bid = data.get("bid", 0) if bid is None else bid
        try:
            card_bid = int(raw_bid)
        except (TypeError, ValueError):
            card_bid = 0
        raw_units = data.get("units") or []
        raw_media = data.get("media") or []
        return cls(
            bid=card_bid,
            title=_clean_str(data.get("title", "")),
            subtitle=_clean_str(data.get("subtitle", "")),
            year=_clean_str(data.get("year", "")),
            status=_clean_str(data.get("status", "Available")) or "Available",
            currency=_clean_str(data.get("currency", "RM")) or "RM",
            description=_clean_str(data.get("description", "")),
            units=[UnitSpec.from_dict(u) for u in raw_units if isinstance(u, dict)],
            media=[MediaItem.from_dict(m) for m in raw_media if isinstance(m, dict)],
        )


# ------------------------------------------------------------------ Offline Pillow media helpers
def media_item_from_file(
    path: str | Path,
    title: str = "",
    kind: str = "photo",
    max_px: int = 1280,
    jpeg_quality: int = 84,
) -> MediaItem:
    """Load an image offline via Pillow, resize proportionally, and base64-encode it.

    - Applies EXIF orientation transpose when available.
    - Keeps ``"floorplan"`` images (and any RGBA/transparent images) as lossless PNG
      so architectural linework stays crisp.
    - Compresses opaque ``"photo"`` images as RGB JPEG.
    """
    src = Path(path)
    norm_kind = _norm_kind(kind)
    max_dim = max(32, int(max_px))
    quality = max(10, min(95, int(jpeg_quality)))

    with Image.open(src) as opened:
        try:
            im = ImageOps.exif_transpose(opened)
        except Exception:
            im = opened
        im.load()

        w, h = im.size
        longest = max(w, h)
        if longest > max_dim and longest > 0:
            scale = max_dim / float(longest)
            new_w = max(1, int(round(w * scale)))
            new_h = max(1, int(round(h * scale)))
            resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS", Image.BICUBIC)
            im = im.resize((new_w, new_h), resample=resample)

        has_alpha = (
            im.mode in ("RGBA", "LA")
            or (im.mode == "P" and "transparency" in im.info)
        )
        use_png = (norm_kind == "floorplan") or has_alpha

        buf = io.BytesIO()
        if use_png:
            out_im = im.convert("RGBA") if has_alpha else im.convert("RGB")
            out_im.save(buf, format="PNG", optimize=True)
            mime = "image/png"
        else:
            out_im = im.convert("RGB")
            out_im.save(buf, format="JPEG", quality=quality, optimize=True)
            mime = "image/jpeg"

    clean_title = (title or "").strip()
    if not clean_title:
        stem = src.stem.replace("_", " ").replace("-", " ").strip()
        clean_title = stem or ("Floor Plan" if norm_kind == "floorplan" else "Photo")

    data_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return MediaItem(title=clean_title, kind=norm_kind, data_b64=data_b64, mime=mime)


def media_item_bytes(item: MediaItem) -> bytes:
    """Decode ``item.data_b64`` safely to raw image bytes (returns ``b""`` on empty/bad input)."""
    if item is None or not getattr(item, "data_b64", ""):
        return b""
    try:
        return base64.b64decode(item.data_b64.encode("ascii"), validate=False)
    except (ValueError, binascii.Error, UnicodeEncodeError):
        return b""


# ------------------------------------------------------------------ CRUD & project persistence
def _cards_dict(prj: Any, create: bool = False) -> dict[str, Any] | None:
    if prj is None:
        return None
    extra = getattr(prj, "extra_doc", None)
    if not isinstance(extra, dict):
        if not create:
            return None
        extra = {}
        prj.extra_doc = extra

    block = extra.get(SHOWCASE_DOC_KEY)
    if not isinstance(block, dict):
        if not create:
            return None
        block = {"version": SHOWCASE_VERSION, "cards": {}}
        extra[SHOWCASE_DOC_KEY] = block

    cards = block.get("cards")
    if not isinstance(cards, dict):
        if not create:
            return None
        cards = {}
        block["cards"] = cards
    block.setdefault("version", SHOWCASE_VERSION)
    return cards


def get_card(prj: Any, bid: int) -> BuildingCard | None:
    """Return the saved :class:`BuildingCard` for *bid*, or ``None`` if none is stored."""
    cards = _cards_dict(prj, create=False)
    if not cards:
        return None
    raw = cards.get(str(int(bid)))
    if not isinstance(raw, dict):
        return None
    return BuildingCard.from_dict(raw, bid=int(bid))


def set_card(prj: Any, bid: int, card: BuildingCard) -> None:
    """Store *card* for *bid* in ``prj.extra_doc["showcase"]`` as a JSON-safe dict."""
    cards = _cards_dict(prj, create=True)
    if cards is None:
        return
    bid_int = int(bid)
    data = card.to_dict()
    data["bid"] = bid_int
    cards[str(bid_int)] = data


def delete_card(prj: Any, bid: int) -> bool:
    """Delete the saved showcase card for *bid*; returns ``True`` if one existed."""
    cards = _cards_dict(prj, create=False)
    if not cards:
        return False
    key = str(int(bid))
    if key in cards:
        del cards[key]
        return True
    return False


def list_cards(prj: Any) -> list[BuildingCard]:
    """Return all saved showcase cards sorted by building ID."""
    cards = _cards_dict(prj, create=False)
    if not cards:
        return []
    out: list[BuildingCard] = []
    for k, raw in cards.items():
        if not isinstance(raw, dict):
            continue
        try:
            bid_int = int(k)
        except (TypeError, ValueError):
            bid_int = int(raw.get("bid", 0))
        out.append(BuildingCard.from_dict(raw, bid=bid_int))
    out.sort(key=lambda c: c.bid)
    return out


# ------------------------------------------------------------------ Live building metrics & fallback card
def building_metrics(prj: Any, bid: int) -> dict[str, Any]:
    """Compute live architectural metrics for building *bid* (returns zeroed dict if missing)."""
    bid_int = int(bid)
    b = prj.building(bid_int) if prj is not None and hasattr(prj, "building") else None
    if b is None:
        return {
            "bid": bid_int,
            "name": f"Building #{bid_int}",
            "height_m": 0.0,
            "footprint_m2": 0.0,
            "footprint_sqft": 0.0,
            "est_floors": 0,
            "gross_floor_m2": 0.0,
            "base_z": 0.0,
            "roof_z": 0.0,
            "centroid_xy": (0.0, 0.0),
        }

    height_m = max(0.0, float(b.height))
    poly = getattr(b, "polygon", None)
    if poly is not None and not poly.is_empty:
        footprint_m2 = max(0.0, float(poly.area))
        c = poly.centroid
        centroid_xy = (float(c.x), float(c.y))
    else:
        footprint_m2 = 0.0
        centroid_xy = (0.0, 0.0)

    footprint_sqft = footprint_m2 * SQM_TO_SQFT
    est_floors = max(1, int(round(height_m / FLOOR_HEIGHT_M)))
    gross_floor_m2 = footprint_m2 * est_floors
    name = (getattr(b, "name", "") or "").strip() or f"Building #{int(b.id)}"
    return {
        "bid": int(b.id),
        "name": name,
        "height_m": height_m,
        "footprint_m2": footprint_m2,
        "footprint_sqft": footprint_sqft,
        "est_floors": est_floors,
        "gross_floor_m2": gross_floor_m2,
        "base_z": float(b.base_z),
        "roof_z": float(b.roof_z),
        "centroid_xy": centroid_xy,
    }


def effective_card(prj: Any, bid: int) -> BuildingCard:
    """Return the saved card for *bid*, or an auto-filled card derived from live geometry."""
    saved = get_card(prj, bid)
    if saved is not None:
        return saved
    m = building_metrics(prj, bid)
    floors = m["est_floors"]
    area = m["footprint_m2"]
    subtitle = (
        f"{floors}-storey · {area:.0f} m² footprint"
        if floors > 0
        else "3D building"
    )
    return BuildingCard(
        bid=int(bid),
        title=m["name"],
        subtitle=subtitle,
        year="",
        status="Available",
        currency="RM",
        description="",
        units=[],
        media=[],
    )


# ------------------------------------------------------------------ Deterministic camera fly-to math
def camera_pose_for_building(
    b: Any,
    current_pos: tuple[float, float, float] | np.ndarray | None = None,
    current_focal: tuple[float, float, float] | np.ndarray | None = None,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Compute a deterministic architectural 3/4 camera pose framing building *b*.

    Preserves the user's current horizontal viewing azimuth when *current_pos* and
    *current_focal* are provided so fly-to transitions glide smoothly without whipping
    around the model.
    """
    poly = getattr(b, "polygon", None)
    if poly is not None and not poly.is_empty:
        minx, miny, maxx, maxy = (float(v) for v in poly.bounds)
    else:
        minx = miny = -5.0
        maxx = maxy = 5.0

    cx = 0.5 * (minx + maxx)
    cy = 0.5 * (miny + maxy)
    width = max(1.0, maxx - minx)
    depth = max(1.0, maxy - miny)

    z0 = float(getattr(b, "base_z", 0.0))
    z1 = float(getattr(b, "roof_z", z0 + 6.0))
    height = max(1.0, z1 - z0)

    focal_z = z0 + 0.45 * height
    focal = np.array([cx, cy, focal_z], dtype=float)

    dist = max(18.0, 2.35 * max(width, depth, height * 1.4))

    az_dir = np.array([0.65, -0.76], dtype=float)
    if current_pos is not None and current_focal is not None:
        cp = np.asarray(current_pos, dtype=float)
        cf = np.asarray(current_focal, dtype=float)
        if cp.size >= 2 and cf.size >= 2:
            dxy = cp[:2] - cf[:2]
            norm = float(np.linalg.norm(dxy))
            if math.isfinite(norm) and norm > 1e-6:
                az_dir = dxy / norm
    az_norm = float(np.linalg.norm(az_dir))
    az_dir = az_dir / (az_norm if az_norm > 1e-12 else 1.0)

    # Gentle ~31 deg architectural look-down: z = focal_z + dist * 0.52, horiz = dist * sqrt(1 - 0.52^2)
    horiz = dist * math.sqrt(max(0.0, 1.0 - 0.52 * 0.52))
    pos = np.array(
        [
            focal[0] + az_dir[0] * horiz,
            focal[1] + az_dir[1] * horiz,
            focal_z + dist * 0.52,
        ],
        dtype=float,
    )
    return (
        (float(pos[0]), float(pos[1]), float(pos[2])),
        (float(focal[0]), float(focal[1]), float(focal[2])),
    )


def interpolate_camera_pose(
    start_pos: tuple[float, float, float] | np.ndarray,
    start_focal: tuple[float, float, float] | np.ndarray,
    end_pos: tuple[float, float, float] | np.ndarray,
    end_focal: tuple[float, float, float] | np.ndarray,
    t: float,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Interpolate camera position & focal point with smooth cubic ease-out on ``t in [0, 1]``."""
    tc = float(np.clip(float(t), 0.0, 1.0))
    u = 1.0 - (1.0 - tc) ** 3

    sp = np.asarray(start_pos, dtype=float)[:3]
    ep = np.asarray(end_pos, dtype=float)[:3]
    sf = np.asarray(start_focal, dtype=float)[:3]
    ef = np.asarray(end_focal, dtype=float)[:3]

    pos = sp + (ep - sp) * u
    focal = sf + (ef - sf) * u
    return (
        (float(pos[0]), float(pos[1]), float(pos[2])),
        (float(focal[0]), float(focal[1]), float(focal[2])),
    )
