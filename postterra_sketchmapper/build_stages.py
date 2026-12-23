"""Step-by-Step Build Stages & Construction Guide engine.

Pure Python + NumPy + Pillow module (zero Qt dependency) that classifies
PostTerra SketchMapper project items (buildings, 3D design/imported models,
and stickers) into three standard construction phases, computes non-destructive
phase visibility filters and dimensional summaries, auto-renders 3D isometric
orthographic phase previews, and exports publication-style Step-by-Step Build
Guide posters (PNG) and self-contained interactive sheets (HTML).
"""
from __future__ import annotations

import base64
import html
import io
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# Standard construction phases
# ---------------------------------------------------------------------------

STAGES: dict[int, str] = {
    1: "Phase 1: Foundation & Framing",
    2: "Phase 2: Shell, Roof & Openings",
    3: "Phase 3: Finishes & Site",
}

STAGE_SHORT_TITLES: dict[int, str] = {
    1: "FOUNDATION & FRAMING",
    2: "SHELL, ROOF & OPENINGS",
    3: "FINISHES & SITE",
}

STAGE_SUBTITLES: dict[int, str] = {
    1: "Piers, Floor Grid & Structural Frame",
    2: "Finished Exterior, Roof & Glazing",
    3: "Completed Build In Situ & Site Context",
}

STAGE_COLORS: dict[int, tuple[int, int, int]] = {
    1: (38, 72, 56),   # Deep forest green
    2: (34, 66, 54),   # Dark pine green
    3: (28, 56, 46),   # Rich evergreen
}

EXTRA_DOC_KEY = "build_stages"

# Source-key patterns (checked against ModelObject.source after stripping "design:")
_STAGE1_SOURCE_EXACT = frozenset({
    "aframe_frame",
    "steel_cpurlin",
    "steel_hollow",
    "pier_deck_grid",
    "aframe_truss",
    "colonnade",
    "arcade",
})

_STAGE1_SOURCE_PREFIXES = (
    "aframe_frame",
    "aframe_truss",
    "steel_",
    "cpurlin",
    "purlin",
    "pier_",
    "pillar_",
    "joist",
    "truss",
    "framing",
    "foundation",
    "footing",
    "beam_",
    "column_",
    "structural",
)

_STAGE2_SOURCE_EXACT = frozenset({
    "aframe_cabin",
    "house_gable",
    "house_two",
    "bungalow",
    "villa",
    "terrace",
    "shophouse",
    "apartment",
    "office",
    "warehouse",
    "factory",
    "kiosk",
    "ramp",
    "ladder",
})

_STAGE2_SOURCE_PREFIXES = (
    "aframe_cabin",
    "house_",
    "cabin",
    "door_",
    "window_",
    "roof_",
    "wall_",
    "stairs_",
    "stair_",
    "escalator",
    "lift",
    "balcony",
    "canopy",
    "awning",
    "shade",
    "cladding",
    "facade",
    "church",
    "gothic",
    "gable",
)

_STAGE3_SOURCE_EXACT = frozenset({
    "bench",
    "lamp",
    "street_lamp",
    "car",
    "palm",
    "shrub",
    "planter",
    "pergola",
    "fence",
    "gate",
    "boundary_wall",
    "water_tank",
    "ac_unit",
})

_STAGE3_SOURCE_PREFIXES = (
    "tree",
    "palm",
    "shrub",
    "bush",
    "hedge",
    "bench",
    "lamp",
    "light",
    "car",
    "vehicle",
    "planter",
    "pergola",
    "fence",
    "gate",
    "furniture",
    "chair",
    "table",
    "sofa",
    "bed",
    "ornament",
    "figure:",
    "auto:tree",
    "auto:ground",
    "site_",
    "outdoor",
    "landscape",
)

# Name keyword regexes (word-boundary aware so substrings don't misfire)
_STAGE1_NAME_RE = re.compile(
    r"\b("
    r"frame[\s\-]*stage|frame[\s\-]*only|timber[\s\-]*frame|steel[\s\-]*frame|"
    r"a[\s\-]*frame[\s\-]*frame|framing|truss(?:es)?|c[\s\-]*purlin|purlin(?:s)?|"
    r"hollow[\s\-]*steel|joist(?:s)?|rafter(?:s)?|pier(?:s)?|footing(?:s)?|"
    r"foundation|pillar(?:s)?|column(?:s)?|beam(?:s)?|girder(?:s)?|subfloor|"
    r"deck[\s\-]*grid|structural|rebar|stud(?:s)?|scaffolding"
    r")\b",
    re.IGNORECASE,
)

_STAGE2_OPENING_FRAME_RE = re.compile(
    r"\b(window|door|glass|glazing|french[\s\-]*door|sliding[\s\-]*door|shutter)\b",
    re.IGNORECASE,
)

_STAGE3_NAME_RE = re.compile(
    r"\b("
    r"tree(?:s)?|pine|oak|palm|shrub(?:s)?|bush(?:es)?|hedge|plant(?:er|s)?|"
    r"flower(?:s)?|grass|lawn|garden|landscape|site|outdoor|in[\s\-]*situ|"
    r"bench(?:es)?|lamp(?:s)?|street[\s\-]*light|lantern|car(?:s)?|truck|"
    r"vehicle|chair(?:s)?|table(?:s)?|sofa|couch|bed|desk|cabinet|furniture|"
    r"ornament(?:s)?|statue|fountain|fence|gate|pergola|patio|pot(?:s)?|"
    r"sticker|sign(?:age)?|decal|person|people|figure|khubaib|water[\s\-]*tank"
    r")\b",
    re.IGNORECASE,
)

_STAGE2_NAME_RE = re.compile(
    r"\b("
    r"cabin|house|bungalow|villa|building|shophouse|warehouse|factory|kiosk|"
    r"wall(?:s)?|roof(?:ing)?|atap|cladding|standing[\s\-]*seam|metal[\s\-]*roof|"
    r"door(?:s)?|window(?:s)?|glass|glazing|stair(?:s|case)?|step(?:s)?|ramp|"
    r"ladder|balcony|canopy|awning|facade|gable|shell|exterior|enclosure|"
    r"finished|loft|deck(?:ing)?|floor(?:ing)?|lantai"
    r")\b",
    re.IGNORECASE,
)

_TAG_STAGE_RE = re.compile(
    r"(?:^|[\s,;])(?:build[_\-\s]?stage|stage|phase)\s*[:=_\-\s]?\s*([123])(?:\b|$)",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class StageSummary:
    """Summary of items and bounding dimensions for a single construction phase."""

    stage: int
    title: str
    subtitle: str
    item_count: int
    building_count: int
    model_count: int
    sticker_count: int
    cumulative_count: int
    item_labels: list[str] = field(default_factory=list)
    width_m: float = 0.0
    length_m: float = 0.0
    height_m: float = 0.0
    bounds: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None

    @property
    def dimensions_text(self) -> str:
        if self.width_m <= 0 and self.length_m <= 0 and self.height_m <= 0:
            return "—"
        return f"{self.width_m:.1f}m W × {self.length_m:.1f}m L × {self.height_m:.1f}m H"


# ---------------------------------------------------------------------------
# Stage parsing & classification
# ---------------------------------------------------------------------------

def _parse_stage_value(val: Any) -> int | None:
    """Convert an explicit stage value (int, '1', 'Phase 2', 'stage:3') into 1..3 or None."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, np.integer)):
        iv = int(val)
        return iv if iv in STAGES else None
    if isinstance(val, float) and math.isfinite(val) and float(val).is_integer():
        iv = int(val)
        return iv if iv in STAGES else None
    if isinstance(val, str):
        s = val.strip()
        if s in ("1", "2", "3"):
            return int(s)
        m = _TAG_STAGE_RE.search(s)
        if m:
            return int(m.group(1))
    return None


def _stage_from_tags(tags: Any) -> int | None:
    if tags is None:
        return None
    if isinstance(tags, str):
        return _parse_stage_value(tags)
    if isinstance(tags, (list, tuple, set, frozenset)):
        for tag in tags:
            parsed = _parse_stage_value(tag)
            if parsed is not None:
                return parsed
    return None


def _stage_from_layer(layer: str) -> int | None:
    if not layer:
        return None
    parsed = _parse_stage_value(layer)
    if parsed is not None:
        return parsed
    low = layer.lower()
    if any(k in low for k in ("foundation", "framing", "frame", "structure", "structural", "pier", "steel")):
        return 1
    if any(k in low for k in ("site", "landscape", "outdoor", "finish", "furniture", "trees", "decor", "context")):
        return 3
    if any(k in low for k in ("shell", "roof", "wall", "exterior", "envelope", "opening")):
        return 2
    return None


def infer_stage(obj_or_building: Any) -> int:
    """Infer construction phase (1, 2, or 3) for a Building, ModelObject, Sticker, or duck-typed item.

    Precedence:
    1. Explicit stage stored on the object (`build_stage`, `stage`, `attributes["build_stage"]`,
       `attributes["stage"]`, `attributes["phase"]`, or `tags`).
    2. Stickers → Phase 3.
    3. `source` string (e.g. `design:aframe_frame` → 1, `design:aframe_cabin` → 2, `design:tree*` → 3).
    4. Name keyword matching (with opening-frame disambiguation so "Window Frame" → 2).
    5. Layer name hint (if layer explicitly names a phase or discipline).
    6. Fallback: Buildings and generic architectural models → Phase 2.
    """
    # 1. Direct attributes
    for attr in ("build_stage", "stage"):
        parsed = _parse_stage_value(getattr(obj_or_building, attr, None))
        if parsed is not None:
            return parsed

    attrs = getattr(obj_or_building, "attributes", None)
    if isinstance(attrs, dict):
        for key in ("build_stage", "stage", "phase"):
            parsed = _parse_stage_value(attrs.get(key))
            if parsed is not None:
                return parsed

    parsed = _stage_from_tags(getattr(obj_or_building, "tags", None))
    if parsed is not None:
        return parsed

    # 2. Stickers (duck-typed so project.py doesn't have to be imported eagerly)
    cls_name = type(obj_or_building).__name__
    if cls_name == "Sticker" or (hasattr(obj_or_building, "decal") and hasattr(obj_or_building, "opacity")
                                 and not hasattr(obj_or_building, "parts")
                                 and not hasattr(obj_or_building, "polygon")):
        return 3

    # 3. Source string classification
    source = str(getattr(obj_or_building, "source", "") or "").strip().lower()
    if source:
        if source.startswith("figure:") or source.startswith("auto:tree") or source.startswith("auto:ground"):
            return 3
        key = source[len("design:"):] if source.startswith("design:") else source
        # Strip file path / extension if imported from a file
        key_stem = Path(key).stem if ("/" in key or "\\" in key or "." in key) else key
        for candidate in (key, key_stem):
            if candidate in _STAGE1_SOURCE_EXACT:
                return 1
            if candidate in _STAGE3_SOURCE_EXACT:
                return 3
            if candidate in _STAGE2_SOURCE_EXACT:
                return 2
            if any(candidate.startswith(p) for p in _STAGE1_SOURCE_PREFIXES):
                return 1
            if any(candidate.startswith(p) for p in _STAGE3_SOURCE_PREFIXES):
                return 3
            if any(candidate.startswith(p) for p in _STAGE2_SOURCE_PREFIXES):
                return 2

    # 4. Name keyword classification
    name = str(getattr(obj_or_building, "name", "") or "").strip()
    if name:
        # Opening frames ("Window Frame", "Door Frame") belong to Phase 2, not structural Phase 1
        if _STAGE1_NAME_RE.search(name) and not _STAGE2_OPENING_FRAME_RE.search(name):
            return 1
        if _STAGE3_NAME_RE.search(name):
            return 3
        if _STAGE2_NAME_RE.search(name):
            return 2

    # 5. Layer name hint
    layer = str(getattr(obj_or_building, "layer", "") or "").strip()
    layer_stage = _stage_from_layer(layer)
    if layer_stage is not None:
        return layer_stage

    # 6. Default: architectural buildings & unlabelled models → Phase 2
    return 2


# ---------------------------------------------------------------------------
# Project-level stage overrides (persisted in Project.extra_doc safely)
# ---------------------------------------------------------------------------

def _overrides_map(prj: Any, create: bool = False) -> dict[str, dict[str, int]]:
    extra = getattr(prj, "extra_doc", None)
    if not isinstance(extra, dict):
        if not create:
            return {"buildings": {}, "models": {}}
        extra = {}
        setattr(prj, "extra_doc", extra)
    raw = extra.get(EXTRA_DOC_KEY)
    if not isinstance(raw, dict):
        if not create:
            return {"buildings": {}, "models": {}}
        raw = {"buildings": {}, "models": {}}
        extra[EXTRA_DOC_KEY] = raw
    raw.setdefault("buildings", {})
    raw.setdefault("models", {})
    return raw


def set_item_stage(prj: Any, kind: str, item_id: int, stage: int | None) -> None:
    """Assign (or clear with `stage=None`) a custom construction phase for an item.

    Stored inside `prj.extra_doc["build_stages"]` so existing `Project.save()` /
    `Project.open()` round-trips overrides transparently without altering `project.py`.
    `kind` is `"building"` (or `"buildings"`) or `"model"` (or `"models"` / `"object"`).
    """
    bucket = "buildings" if kind.lower().startswith("b") else "models"
    key = str(int(item_id))
    if stage is None:
        omap = _overrides_map(prj, create=False)
        omap.get(bucket, {}).pop(key, None)
        return
    parsed = _parse_stage_value(stage)
    if parsed is None:
        raise ValueError(f"Invalid build stage {stage!r}; expected 1, 2, 3, or None.")
    omap = _overrides_map(prj, create=True)
    omap[bucket][key] = parsed


def clear_stage_overrides(prj: Any) -> None:
    """Remove all custom stage overrides stored on *prj*."""
    extra = getattr(prj, "extra_doc", None)
    if isinstance(extra, dict):
        extra.pop(EXTRA_DOC_KEY, None)


def _component_stage(prj: Any, kind: str, item_id: int) -> int | None:
    """Check if *item_id* belongs to a ComponentDef with an explicit `build_stage` attribute."""
    groups = getattr(prj, "groups", None) or ()
    defs = getattr(prj, "definitions", None) or ()
    if not groups or not defs:
        return None
    def_by_name = {d.name: d for d in defs}
    member_attr = "buildings" if kind == "building" else "models"
    for g in groups:
        if not getattr(g, "definition", ""):
            continue
        if item_id in getattr(g, member_attr, ()):
            comp = def_by_name.get(g.definition)
            if comp is not None and isinstance(getattr(comp, "attributes", None), dict):
                for k in ("build_stage", "stage", "phase"):
                    parsed = _parse_stage_value(comp.attributes.get(k))
                    if parsed is not None:
                        return parsed
    return None


def get_item_stage(prj: Any | None, kind: str, obj: Any) -> int:
    """Resolve the effective stage (1..3) of *obj*, honoring project overrides first."""
    if prj is not None:
        bucket = "buildings" if kind.lower().startswith("b") else "models"
        omap = _overrides_map(prj, create=False)
        oid = getattr(obj, "id", None)
        if oid is not None:
            saved = _parse_stage_value(omap.get(bucket, {}).get(str(int(oid))))
            if saved is not None:
                return saved
            comp_stage = _component_stage(prj, "building" if bucket == "buildings" else "model", int(oid))
            if comp_stage is not None:
                return comp_stage
    return infer_stage(obj)


# ---------------------------------------------------------------------------
# Phase visibility & dimensional planning
# ---------------------------------------------------------------------------

def _item_label(kind: str, obj: Any) -> str:
    name = str(getattr(obj, "name", "") or "").strip()
    if name:
        return name
    oid = getattr(obj, "id", None)
    if kind == "building":
        return f"Building #{oid}" if oid is not None else "Building"
    if kind == "sticker":
        return "Sticker"
    source = str(getattr(obj, "source", "") or "").strip()
    if source.startswith("design:"):
        return source[len("design:"):].replace("_", " ").title()
    return f"Model #{oid}" if oid is not None else "3D Model"


def _building_bounds(b: Any) -> tuple[np.ndarray, np.ndarray] | None:
    poly = getattr(b, "polygon", None)
    if poly is None or poly.is_empty:
        return None
    x0, y0, x1, y1 = poly.bounds
    z0 = float(getattr(b, "base_z", 0.0))
    z1 = float(getattr(b, "top_z", None) if getattr(b, "top_z", None) is not None else getattr(b, "roof_z", z0))
    roof = getattr(b, "roof", None)
    if roof is not None and getattr(roof, "solid", None) is not None:
        rv = np.asarray(roof.solid.vertices, float)
        if len(rv):
            x0, y0, z0 = min(x0, float(rv[:, 0].min())), min(y0, float(rv[:, 1].min())), min(z0, float(rv[:, 2].min()))
            x1, y1, z1 = max(x1, float(rv[:, 0].max())), max(y1, float(rv[:, 1].max())), max(z1, float(rv[:, 2].max()))
    return np.array([x0, y0, z0], float), np.array([x1, y1, z1], float)


def _model_bounds(m: Any) -> tuple[np.ndarray, np.ndarray] | None:
    if hasattr(m, "bounds") and callable(m.bounds):
        try:
            lo, hi = m.bounds()
            return np.asarray(lo, float)[:3], np.asarray(hi, float)[:3]
        except Exception:
            pass
    return None


def _combined_bounds(buildings: list[Any], models: list[Any]) -> tuple[np.ndarray, np.ndarray] | None:
    lows, highs = [], []
    for b in buildings:
        bb = _building_bounds(b)
        if bb is not None:
            lows.append(bb[0])
            highs.append(bb[1])
    for m in models:
        mb = _model_bounds(m)
        if mb is not None:
            lows.append(mb[0])
            highs.append(mb[1])
    if not lows:
        return None
    lo = np.min(np.vstack(lows), axis=0)
    hi = np.max(np.vstack(highs), axis=0)
    return lo, hi


def items_for_phase(prj: Any, max_stage: int | None, cumulative: bool = True) -> dict[str, list[Any]]:
    """Compute non-destructive visibility partitions for stepping to *max_stage* (1, 2, 3, or None=All).

    Returns a dict with:
    - `visible_buildings`, `hidden_buildings`: lists of `Building` objects
    - `visible_objects`, `hidden_objects`: lists of `ModelObject` objects
    - `visible_building_ids`, `hidden_building_ids`: lists of building `int` IDs
    - `visible_object_ids`, `hidden_object_ids`: lists of model `int` IDs
    - `visible_stickers`, `hidden_stickers`: lists of `Sticker` objects
    """
    limit = 3 if max_stage is None else int(max_stage)

    def _is_vis(stage: int) -> bool:
        return (stage <= limit) if cumulative else (stage == limit)

    vis_b, hid_b = [], []
    for b in getattr(prj, "buildings", ()) or ():
        st = get_item_stage(prj, "building", b)
        (vis_b if _is_vis(st) else hid_b).append(b)

    vis_m, hid_m = [], []
    for m in getattr(prj, "models", ()) or ():
        st = get_item_stage(prj, "model", m)
        (vis_m if _is_vis(st) else hid_m).append(m)

    vis_b_ids = {b.id for b in vis_b}
    vis_m_ids = {m.id for m in vis_m}

    vis_st, hid_st = [], []
    for st_obj in getattr(prj, "stickers", ()) or ():
        st_phase = infer_stage(st_obj)
        owner_ok = True
        if getattr(st_obj, "building_id", None) is not None and st_obj.building_id not in vis_b_ids:
            owner_ok = False
        if getattr(st_obj, "model_id", None) is not None and st_obj.model_id not in vis_m_ids:
            owner_ok = False
        (vis_st if (_is_vis(st_phase) and owner_ok) else hid_st).append(st_obj)

    return {
        "visible_buildings": vis_b,
        "hidden_buildings": hid_b,
        "visible_objects": vis_m,
        "hidden_objects": hid_m,
        "visible_building_ids": [b.id for b in vis_b],
        "hidden_building_ids": [b.id for b in hid_b],
        "visible_object_ids": [m.id for m in vis_m],
        "hidden_object_ids": [m.id for m in hid_m],
        "visible_stickers": vis_st,
        "hidden_stickers": hid_st,
    }


def stage_plan(prj: Any) -> list[StageSummary]:
    """Return a 3-element `[StageSummary]` list (Phase 1, 2, 3) with counts, labels, and bounding dimensions."""
    buildings = list(getattr(prj, "buildings", ()) or ())
    models = list(getattr(prj, "models", ()) or ())
    stickers = list(getattr(prj, "stickers", ()) or ())

    by_stage_b: dict[int, list[Any]] = {1: [], 2: [], 3: []}
    by_stage_m: dict[int, list[Any]] = {1: [], 2: [], 3: []}
    by_stage_s: dict[int, list[Any]] = {1: [], 2: [], 3: []}

    for b in buildings:
        by_stage_b[get_item_stage(prj, "building", b)].append(b)
    for m in models:
        by_stage_m[get_item_stage(prj, "model", m)].append(m)
    for s in stickers:
        by_stage_s[infer_stage(s)].append(s)

    summaries: list[StageSummary] = []
    cum_b: list[Any] = []
    cum_m: list[Any] = []
    cum_count = 0

    for st in (1, 2, 3):
        sb, sm, ss = by_stage_b[st], by_stage_m[st], by_stage_s[st]
        cum_b.extend(sb)
        cum_m.extend(sm)
        count = len(sb) + len(sm) + len(ss)
        cum_count += count

        labels = (
            [_item_label("building", b) for b in sb]
            + [_item_label("model", m) for m in sm]
            + [_item_label("sticker", s) for s in ss]
        )

        bb = _combined_bounds(cum_b, cum_m)
        if bb is not None:
            lo, hi = bb
            span = np.maximum(hi - lo, 0.0)
            w, l, h = float(span[0]), float(span[1]), float(span[2])
            bounds_tuple = (
                (float(lo[0]), float(lo[1]), float(lo[2])),
                (float(hi[0]), float(hi[1]), float(hi[2])),
            )
        else:
            w = l = h = 0.0
            bounds_tuple = None

        summaries.append(StageSummary(
            stage=st,
            title=STAGES[st],
            subtitle=STAGE_SUBTITLES[st],
            item_count=count,
            building_count=len(sb),
            model_count=len(sm),
            sticker_count=len(ss),
            cumulative_count=cum_count,
            item_labels=labels,
            width_m=w,
            length_m=l,
            height_m=h,
            bounds=bounds_tuple,
        ))
    return summaries


# ---------------------------------------------------------------------------
# Font & Image normalization helpers
# ---------------------------------------------------------------------------

def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "C:/Windows/Fonts/calibrib.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/calibri.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "DejaVuSans.ttf",
        ]
    )
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


def _normalize_image(img: Any) -> Image.Image | None:
    """Convert a PIL.Image, numpy ndarray, or Qt QImage into an RGB PIL.Image without hard Qt imports."""
    if img is None:
        return None
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    if isinstance(img, np.ndarray):
        arr = np.asarray(img)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        if arr.dtype != np.uint8:
            if np.issubdtype(arr.dtype, np.floating) and arr.size and float(np.nanmax(arr)) <= 1.0:
                arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
            else:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.shape[-1] == 4:
            return Image.fromarray(arr, mode="RGBA").convert("RGB")
        return Image.fromarray(arr[:, :, :3], mode="RGB")
    # Duck-typed QImage / QPixmap conversion without importing PySide6 at module top level
    if hasattr(img, "toImage") and callable(img.toImage):
        img = img.toImage()
    if hasattr(img, "width") and hasattr(img, "height") and hasattr(img, "save"):
        try:
            from PySide6 import QtCore  # type: ignore

            qbuf = QtCore.QBuffer()
            qbuf.open(QtCore.QIODevice.WriteOnly)
            img.save(qbuf, "PNG")
            data = bytes(qbuf.data())
            qbuf.close()
            if data:
                return Image.open(io.BytesIO(data)).convert("RGB")
        except Exception:
            pass
    return None


def _fit_image(im: Image.Image, target_w: int, target_h: int,
               bg: tuple[int, int, int] = (244, 247, 249)) -> Image.Image:
    """Scale *im* cleanly to fit inside (target_w, target_h) preserving aspect ratio."""
    canvas = Image.new("RGB", (target_w, target_h), bg)
    if im.width <= 0 or im.height <= 0:
        return canvas
    scale = min(target_w / im.width, target_h / im.height)
    nw = max(1, int(round(im.width * scale)))
    nh = max(1, int(round(im.height * scale)))
    resized = im.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas.paste(resized, ((target_w - nw) // 2, (target_h - nh) // 2))
    return canvas


# ---------------------------------------------------------------------------
# Pure NumPy + PIL 3D Isometric Orthographic Renderer
# ---------------------------------------------------------------------------

def _collect_stage_meshes(prj: Any, max_stage: int | None) -> list[tuple[np.ndarray, np.ndarray, tuple[int, int, int]]]:
    """Gather `(vertices, faces, rgb)` tuples for all visible objects at *max_stage*."""
    vis = items_for_phase(prj, max_stage)
    hid_b = set(vis["hidden_building_ids"])
    hid_m = set(vis["hidden_object_ids"])

    meshes: list[tuple[np.ndarray, np.ndarray, tuple[int, int, int]]] = []

    # Try Project.model_objects first (handles extruded buildings + models cleanly)
    scene_objs = []
    if hasattr(prj, "model_objects") and callable(prj.model_objects):
        try:
            scene_objs = prj.model_objects(hidden=hid_b, hidden_models=hid_m, scan=False)
        except Exception:
            scene_objs = []

    # Fallback: if buildings exist in the project but haven't been extruded to building_mesh yet
    has_building_objs = any(getattr(o, "building_ids", None) is not None for o in scene_objs)
    if vis["visible_buildings"] and not has_building_objs:
        try:
            from .outlines import FLOOR, ROOF, WALL, extrude_buildings
            from .project import DEFAULT_COLORS
            bm = extrude_buildings(vis["visible_buildings"])
            colors = getattr(prj, "colors", None) or DEFAULT_COLORS
            if bm is not None and len(bm.faces):
                for kind in (FLOOR, WALL, ROOF):
                    mask = bm.kinds == kind
                    if mask.any():
                        f = bm.faces[mask]
                        c = tuple(int(v) for v in colors.get(kind, (255, 255, 255))[:3])
                        meshes.append((np.asarray(bm.vertices, float), np.asarray(f, np.int64), c))
        except Exception:
            pass

    for o in scene_objs:
        v = np.asarray(o.vertices, float)
        f = np.asarray(o.faces, np.int64)
        if not len(v) or not len(f):
            continue
        rgb = (255, 255, 255)
        if getattr(o, "image", None) is not None:
            try:
                img_arr = np.asarray(o.image)
                if img_arr.ndim == 3 and img_arr.shape[-1] >= 3 and img_arr.size:
                    mean_rgb = img_arr[:, :, :3].reshape(-1, 3).mean(axis=0)
                    rgb = tuple(int(np.clip(round(c), 0, 255)) for c in mean_rgb)
            except Exception:
                pass
        elif getattr(o, "color", None) is not None:
            rgb = tuple(int(np.clip(round(float(c)), 0, 255)) for c in o.color[:3])
        meshes.append((v, f, rgb))

    return meshes


def _make_studio_backdrop(width: int, height: int, stage: int) -> Image.Image:
    """Create a crisp architectural studio gradient backdrop tailored to *stage*."""
    if stage == 3:
        top = np.array([228, 238, 231], dtype=float)
        mid = np.array([242, 246, 241], dtype=float)
        bot = np.array([216, 227, 212], dtype=float)
    else:
        top = np.array([237, 241, 246], dtype=float)
        mid = np.array([247, 249, 251], dtype=float)
        bot = np.array([229, 235, 241], dtype=float)

    t = np.linspace(0.0, 1.0, height, dtype=float)[:, None]
    horizon = 0.62
    upper = np.clip(t / horizon, 0.0, 1.0)
    lower = np.clip((t - horizon) / (1.0 - horizon), 0.0, 1.0)
    col = np.where(t <= horizon, top * (1.0 - upper) + mid * upper, mid * (1.0 - lower) + bot * lower)
    arr = np.repeat(col[:, None, :], width, axis=1).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _subdivide_large_triangles(
    v: np.ndarray,
    f: np.ndarray,
    max_edge: float,
    max_passes: int = 3,
    max_tris: int = 12000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Subdivide large triangles via midpoint 1-to-4 splits so painter's sorting stays depth-accurate.

    Returns `(tri_pts, was_subdivided)` where `tri_pts` has shape `(M, 3, 3)` and
    `was_subdivided` is a bool mask of shape `(M,)` indicating triangles generated by splitting.
    """
    pts = v[f]  # (N, 3, 3)
    sub_flag = np.zeros(len(pts), dtype=bool)
    if max_edge <= 1e-6 or len(pts) == 0:
        return pts, sub_flag, np.arange(len(pts))

    for _ in range(max_passes):
        if len(pts) >= max_tris:
            break
        e0 = np.linalg.norm(pts[:, 1] - pts[:, 0], axis=1)
        e1 = np.linalg.norm(pts[:, 2] - pts[:, 1], axis=1)
        e2 = np.linalg.norm(pts[:, 0] - pts[:, 2], axis=1)
        big = np.maximum(np.maximum(e0, e1), e2) > max_edge
        if not np.any(big):
            break
        keep_pts = pts[~big]
        keep_flag = sub_flag[~big]
        bp = pts[big]
        p0, p1, p2 = bp[:, 0], bp[:, 1], bp[:, 2]
        m01 = 0.5 * (p0 + p1)
        m12 = 0.5 * (p1 + p2)
        m20 = 0.5 * (p2 + p0)
        new_pts = np.concatenate([
            np.stack([p0, m01, m20], axis=1),
            np.stack([m01, p1, m12], axis=1),
            np.stack([m20, m12, p2], axis=1),
            np.stack([m01, m12, m20], axis=1),
        ], axis=0)
        new_flag = np.ones(len(new_pts), dtype=bool)
        pts = np.concatenate([keep_pts, new_pts], axis=0) if len(keep_pts) else new_pts
        sub_flag = np.concatenate([keep_flag, new_flag], axis=0) if len(keep_pts) else new_flag

    return pts, sub_flag, np.arange(len(pts))


def render_phase_preview(
    prj: Any,
    max_stage: int | None = 3,
    width: int = 720,
    height: int = 440,
    annotate_dims: bool = True,
    azimuth_deg: float = 34.0,
    elevation_deg: float = 21.0,
) -> Image.Image:
    """Auto-render a clean 3D isometric orthographic projection of *prj* at *max_stage*.

    Uses only NumPy and Pillow (no Qt/VTK dependency) with soft directional shading,
    midpoint subdivision for accurate depth sorting, subtle ground plane grid & cast
    shadow, and crisp architectural dimension callouts.
    """
    stage_num = 3 if max_stage is None else max(1, min(3, int(max_stage)))
    img = _make_studio_backdrop(width, height, stage_num)
    draw = ImageDraw.Draw(img, "RGBA")

    meshes = _collect_stage_meshes(prj, max_stage)
    if not meshes:
        font_h = _load_font(20, bold=True)
        font_s = _load_font(14, bold=False)
        msg = f"Phase {stage_num}: No geometry assigned yet"
        sub = "Assign items to this phase or add components to populate the view."
        draw.text((width // 2, height // 2 - 14), msg, fill=(90, 102, 112), font=font_h, anchor="mm")
        draw.text((width // 2, height // 2 + 16), sub, fill=(132, 142, 150), font=font_s, anchor="mm")
        return img

    # Camera orthonormal basis for architectural isometric orthographic view
    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    view_from = np.array([
        math.sin(az) * math.cos(el),
        -math.cos(az) * math.cos(el),
        math.sin(el),
    ], dtype=float)
    view_from /= np.linalg.norm(view_from)
    world_up = np.array([0.0, 0.0, 1.0], dtype=float)
    cam_right = np.cross(world_up, view_from)
    cam_right /= np.linalg.norm(cam_right)
    cam_up = np.cross(view_from, cam_right)
    cam_up /= np.linalg.norm(cam_up)

    # Combine all vertices to establish world bounds & framing
    all_v = np.vstack([v for v, _f, _c in meshes])
    lo = all_v.min(axis=0)
    hi = all_v.max(axis=0)
    center = 0.5 * (lo + hi)
    span = np.maximum(hi - lo, 0.01)

    # Project bounding box corners to compute tight isometric screen scale
    corners = np.array([
        [lo[0], lo[1], lo[2]], [hi[0], lo[1], lo[2]],
        [lo[0], hi[1], lo[2]], [hi[0], hi[1], lo[2]],
        [lo[0], lo[1], hi[2]], [hi[0], lo[1], hi[2]],
        [lo[0], hi[1], hi[2]], [hi[0], hi[1], hi[2]],
    ], dtype=float)
    c_rel = corners - center
    cu = c_rel @ cam_right
    cv = c_rel @ cam_up
    u_span = max(float(cu.max() - cu.min()), 0.5)
    v_span = max(float(cv.max() - cv.min()), 0.5)

    pad_x = 0.68 if annotate_dims else 0.84
    pad_y = 0.72 if annotate_dims else 0.84
    scale = min((width * pad_x) / u_span, (height * pad_y) / v_span)

    u_mid = 0.5 * float(cu.min() + cu.max())
    v_mid = 0.5 * float(cv.min() + cv.max())
    cx_px = width * (0.47 if annotate_dims else 0.50)
    cy_px = height * 0.49

    def project(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rel = pts - center
        pu = (rel @ cam_right - u_mid) * scale + cx_px
        pv = cy_px - (rel @ cam_up - v_mid) * scale
        depth = rel @ view_from  # larger depth = closer to camera
        return pu, pv, depth

    # Draw subtle ground plane grid & soft floor pad at z = lo[2]
    ground_z = float(lo[2])
    gx_pad = max(span[0], span[1], 2.0) * 0.30
    gx0, gx1 = float(lo[0] - gx_pad), float(hi[0] + gx_pad)
    gy0, gy1 = float(lo[1] - gx_pad), float(hi[1] + gx_pad)

    pad_pts = np.array([
        [gx0, gy0, ground_z], [gx1, gy0, ground_z],
        [gx1, gy1, ground_z], [gx0, gy1, ground_z],
    ], dtype=float)
    px, py, _ = project(pad_pts)
    pad_fill = (206, 220, 200, 125) if stage_num == 3 else (225, 232, 238, 120)
    draw.polygon(list(zip(px.tolist(), py.tolist())), fill=pad_fill)

    # Subtle isometric grid lines
    grid_step = max(1.0, round(max(span[0], span[1]) / 6.0))
    grid_col = (176, 192, 174, 95) if stage_num == 3 else (196, 206, 216, 110)
    gx_vals = np.arange(math.floor(gx0 / grid_step) * grid_step, gx1 + 1e-6, grid_step)
    gy_vals = np.arange(math.floor(gy0 / grid_step) * grid_step, gy1 + 1e-6, grid_step)
    for x in gx_vals:
        if gx0 <= x <= gx1:
            lx, ly, _ = project(np.array([[x, gy0, ground_z], [x, gy1, ground_z]]))
            draw.line([(lx[0], ly[0]), (lx[1], ly[1])], fill=grid_col, width=1)
    for y in gy_vals:
        if gy0 <= y <= gy1:
            lx, ly, _ = project(np.array([[gx0, y, ground_z], [gx1, y, ground_z]]))
            draw.line([(lx[0], ly[0]), (lx[1], ly[1])], fill=grid_col, width=1)

    # Soft directional ground shadow projected along sun direction
    sun = np.array([-0.46, -0.52, 0.72], dtype=float)
    sun /= np.linalg.norm(sun)
    fill_light = np.array([0.55, -0.20, 0.81], dtype=float)
    fill_light /= np.linalg.norm(fill_light)

    shadow_img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    shadow_draw = ImageDraw.Draw(shadow_img, "RGBA")
    total_tris = sum(len(f) for _v, f, _c in meshes)
    draw_shadows = total_tris <= 12000
    max_edge = float(max(span)) * 0.14

    # Assemble all triangles for unified back-to-front painter's sort
    tri_xy_list: list[np.ndarray] = []
    tri_depth_list: list[np.ndarray] = []
    tri_fill_list: list[np.ndarray] = []
    tri_edge_list: list[np.ndarray] = []
    tri_is_sub_list: list[np.ndarray] = []

    for v, f, rgb in meshes:
        if len(f) == 0:
            continue
        if draw_shadows:
            dz = np.maximum(v[:, 2] - ground_z, 0.0)
            t_hit = dz / max(float(sun[2]), 0.1)
            sh_v = np.column_stack([
                v[:, 0] - t_hit * sun[0],
                v[:, 1] - t_hit * sun[1],
                np.full(len(v), ground_z),
            ])
            sx, sy, _ = project(sh_v)
            for tri in f:
                shadow_draw.polygon(
                    [(float(sx[tri[0]]), float(sy[tri[0]])),
                     (float(sx[tri[1]]), float(sy[tri[1]])),
                     (float(sx[tri[2]]), float(sy[tri[2]]))],
                    fill=(42, 54, 62, 28),
                )

        pts3, sub_flag, _ = _subdivide_large_triangles(v, f, max_edge=max_edge, max_passes=3, max_tris=9000)
        p0, p1, p2 = pts3[:, 0], pts3[:, 1], pts3[:, 2]
        cross = np.cross(p1 - p0, p2 - p0)
        norm_len = np.linalg.norm(cross, axis=1, keepdims=True)
        valid = norm_len[:, 0] > 1e-10
        if not np.any(valid):
            continue
        pts3 = pts3[valid]
        sub_flag = sub_flag[valid]
        normals = cross[valid] / norm_len[valid]

        # Ensure two-sided normals always face the camera hemisphere
        dot_view = normals @ view_from
        normals = np.where(dot_view[:, None] < 0.0, -normals, normals)

        # Architectural three-point shading
        nd1 = np.clip(normals @ sun, 0.0, 1.0)
        nd2 = np.clip(normals @ fill_light, 0.0, 1.0)
        z_tint = 0.06 * np.clip(normals[:, 2], -1.0, 1.0)
        lum = np.clip(0.38 + 0.46 * nd1 + 0.18 * nd2 + z_tint, 0.20, 1.12)

        base_col = np.array(rgb, dtype=float)
        shaded = np.clip(base_col[None, :] * lum[:, None], 0, 255).astype(np.uint8)
        edge_col = np.clip(shaded.astype(float) * 0.74, 0, 255).astype(np.uint8)

        flat_pts = pts3.reshape(-1, 3)
        pu, pv, pz = project(flat_pts)
        n_t = len(pts3)
        pu = pu.reshape(n_t, 3)
        pv = pv.reshape(n_t, 3)
        pz = pz.reshape(n_t, 3)
        pts2d = np.stack([pu, pv], axis=-1)  # (N, 3, 2)
        depths = pz.mean(axis=1)

        tri_xy_list.append(pts2d)
        tri_depth_list.append(depths)
        tri_fill_list.append(shaded)
        tri_edge_list.append(edge_col)
        tri_is_sub_list.append(sub_flag)

    if draw_shadows:
        img = Image.alpha_composite(img.convert("RGBA"), shadow_img).convert("RGB")
        draw = ImageDraw.Draw(img, "RGBA")

    if tri_xy_list:
        all_xy = np.vstack(tri_xy_list)
        all_depth = np.concatenate(tri_depth_list)
        all_fill = np.vstack(tri_fill_list)
        all_edge = np.vstack(tri_edge_list)
        all_sub = np.concatenate(tri_is_sub_list)

        order = np.argsort(all_depth, kind="mergesort")
        outline_enabled = len(order) <= 14000

        for idx in order:
            poly = all_xy[idx]
            coords = [
                (float(poly[0, 0]), float(poly[0, 1])),
                (float(poly[1, 0]), float(poly[1, 1])),
                (float(poly[2, 0]), float(poly[2, 1])),
            ]
            fc = (int(all_fill[idx, 0]), int(all_fill[idx, 1]), int(all_fill[idx, 2]), 255)
            # Subdivided large surfaces use matching outline to avoid internal seam lines;
            # crisp beams/members keep a subtle darker architectural edge
            if outline_enabled and not all_sub[idx]:
                ec = (int(all_edge[idx, 0]), int(all_edge[idx, 1]), int(all_edge[idx, 2]), 180)
            else:
                ec = fc
            draw.polygon(coords, fill=fc, outline=ec)

    # Crisp architectural dimension callouts placed cleanly outside the 3D silhouette
    if annotate_dims and (span[0] > 0.05 or span[1] > 0.05 or span[2] > 0.05):
        dim_font = _load_font(max(11, int(round(height * 0.030))), bold=True)
        dim_col = (34, 58, 48, 235)
        tick_col = (34, 58, 48, 155)

        def _draw_dim_line(p_a: np.ndarray, p_b: np.ndarray, offset_3d: np.ndarray,
                           label: str, text_offset_px: tuple[float, float] = (0.0, 0.0)) -> None:
            pa = p_a + offset_3d
            pb = p_b + offset_3d
            xs, ys, _ = project(np.array([p_a, pa, pb, p_b], dtype=float))
            draw.line([(xs[0], ys[0]), (xs[1], ys[1])], fill=tick_col, width=1)
            draw.line([(xs[3], ys[3]), (xs[2], ys[2])], fill=tick_col, width=1)
            draw.line([(xs[1], ys[1]), (xs[2], ys[2])], fill=dim_col, width=2)
            vx, vy = float(xs[2] - xs[1]), float(ys[2] - ys[1])
            seg_len = math.hypot(vx, vy)
            if seg_len > 14.0:
                ux, uy = vx / seg_len, vy / seg_len
                nx, ny = -uy, ux
                ah = 6.0
                for (ex, ey, sgn) in ((xs[1], ys[1], 1.0), (xs[2], ys[2], -1.0)):
                    tip = (float(ex), float(ey))
                    a1 = (float(ex + sgn * ux * ah + nx * 3.0), float(ey + sgn * uy * ah + ny * 3.0))
                    a2 = (float(ex + sgn * ux * ah - nx * 3.0), float(ey + sgn * uy * ah - ny * 3.0))
                    draw.polygon([tip, a1, a2], fill=dim_col)
            mx = 0.5 * (float(xs[1]) + float(xs[2])) + text_offset_px[0]
            my = 0.5 * (float(ys[1]) + float(ys[2])) + text_offset_px[1]
            # Clamp pill cleanly inside canvas bounds
            bbox = draw.textbbox((mx, my), label, font=dim_font, anchor="mm")
            bw_half = 0.5 * (bbox[2] - bbox[0]) + 6
            bh_half = 0.5 * (bbox[3] - bbox[1]) + 4
            mx = min(max(mx, bw_half + 6), width - bw_half - 6)
            my = min(max(my, bh_half + 6), height - bh_half - 6)
            bbox = draw.textbbox((mx, my), label, font=dim_font, anchor="mm")
            pad = 5
            draw.rounded_rectangle(
                [bbox[0] - pad, bbox[1] - 2, bbox[2] + pad, bbox[3] + 2],
                radius=4,
                fill=(255, 255, 255, 228),
                outline=(196, 210, 202, 215),
                width=1,
            )
            draw.text((mx, my), label, fill=(28, 46, 38, 255), font=dim_font, anchor="mm")

        off_d = max(span[0], span[1]) * 0.14
        if span[0] > 0.05:
            _draw_dim_line(
                np.array([lo[0], lo[1], ground_z]),
                np.array([hi[0], lo[1], ground_z]),
                np.array([0.0, -off_d, 0.0]),
                f"{span[0]:.1f}m Width",
                text_offset_px=(-12.0, 15.0),
            )
        if span[1] > 0.05:
            _draw_dim_line(
                np.array([hi[0], lo[1], ground_z]),
                np.array([hi[0], hi[1], ground_z]),
                np.array([off_d, 0.0, 0.0]),
                f"{span[1]:.1f}m Length",
                text_offset_px=(22.0, 14.0),
            )
        if span[2] > 0.05:
            # Place vertical height line cleanly to the far right of the silhouette
            right_dir = np.array([cam_right[0], cam_right[1], 0.0], dtype=float)
            rn = float(np.linalg.norm(right_dir))
            if rn > 1e-6:
                right_dir /= rn
            _draw_dim_line(
                np.array([hi[0], hi[1], lo[2]]),
                np.array([hi[0], hi[1], hi[2]]),
                right_dir * (off_d * 1.15),
                f"{span[2]:.1f}m Height",
                text_offset_px=(46.0, 0.0),
            )

    return img


# ---------------------------------------------------------------------------
# Publication-style Step-by-Step Build Guide PNG Poster Exporter
# ---------------------------------------------------------------------------

def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: Any, max_width: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    lines: list[str] = []
    cur = words[0]
    for w in words[1:]:
        trial = f"{cur} {w}"
        if draw.textlength(trial, font=font) <= max_width:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines


def _resolve_phase_images(
    prj: Any,
    phase_images: dict[int, Any] | None,
    preview_w: int = 720,
    preview_h: int = 430,
) -> dict[int, Image.Image]:
    resolved: dict[int, Image.Image] = {}
    provided = phase_images or {}
    for st in (1, 2, 3):
        raw = provided.get(st) if st in provided else provided.get(str(st))
        im = _normalize_image(raw)
        if im is None:
            im = render_phase_preview(prj, max_stage=st, width=preview_w, height=preview_h, annotate_dims=True)
        else:
            im = _fit_image(im, preview_w, preview_h)
        resolved[st] = im
    return resolved


def export_build_guide_png(
    prj: Any,
    out_path: str | Path,
    phase_images: dict[int, Any] | None = None,
    title: str = "STEP-BY-STEP BUILD GUIDE",
) -> Path:
    """Compose and save a crisp, publication-style vertical infographic PNG poster.

    Features a bold architectural header, overall dimensions badge, and 3 phase cards
    (Phase 1, Phase 2, Phase 3) with dark forest-green phase pills, bulleted checklists,
    dimensions callouts, and rendered phase previews (using supplied snapshots or
    auto-rendered 3D isometric orthographic projections).
    """
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    summaries = stage_plan(prj)
    W, H = 1240, 1820
    margin = 46

    # Clean studio gradient background (crisp cool white top → subtle slate-sage bottom)
    bg_arr = np.zeros((H, W, 3), dtype=np.uint8)
    t = np.linspace(0.0, 1.0, H)[:, None]
    top_c = np.array([247, 249, 251], dtype=float)
    bot_c = np.array([235, 241, 238], dtype=float)
    grad = (top_c * (1.0 - t) + bot_c * t).astype(np.uint8)
    bg_arr[:, :, :] = grad[:, None, :]
    poster = Image.fromarray(bg_arr, mode="RGB")
    draw = ImageDraw.Draw(poster, "RGBA")

    # Typography
    f_title = _load_font(40, bold=True)
    f_badge = _load_font(16, bold=True)
    f_pill = _load_font(20, bold=True)
    f_phase_h = _load_font(25, bold=True)
    f_phase_sub = _load_font(15, bold=False)
    f_dim = _load_font(15, bold=True)
    f_bullet = _load_font(15, bold=False)
    f_meta = _load_font(13, bold=False)

    # Outer architectural frame accent line at very top
    draw.rectangle([0, 0, W, 8], fill=(36, 66, 53, 255))

    # Header Title
    header_title = (title or "STEP-BY-STEP BUILD GUIDE").strip().upper()
    if draw.textlength(header_title, font=f_title) > (W - 2 * margin):
        f_title = _load_font(31, bold=True)
    draw.text((W // 2, 54), header_title, fill=(24, 34, 30, 255), font=f_title, anchor="mm")

    # Overall dimensions badge pill
    overall = summaries[-1]
    total_items = overall.cumulative_count
    prj_name = str(getattr(prj, "title", "") or "").strip()
    badge_parts = []
    if prj_name:
        badge_parts.append(prj_name.upper())
    badge_parts.append(f"OVERALL: {overall.dimensions_text}")
    badge_parts.append(f"{total_items} ITEM{'S' if total_items != 1 else ''}")
    badge_text = "   •   ".join(badge_parts)
    bw = int(draw.textlength(badge_text, font=f_badge)) + 44
    bx0 = (W - bw) // 2
    by0, by1 = 92, 126
    draw.rounded_rectangle([bx0, by0, bx0 + bw, by1], radius=17, fill=(36, 66, 53, 255))
    draw.text((W // 2, (by0 + by1) // 2), badge_text, fill=(245, 250, 247, 255), font=f_badge, anchor="mm")

    # Subtle divider line under header
    draw.line([(margin, 146), (W - margin, 146)], fill=(208, 218, 213, 255), width=2)

    # Render / fit all 3 phase images
    card_w = W - 2 * margin
    card_h = 500
    card_gap = 28
    left_w = 382
    img_pad = 18
    img_w = card_w - left_w - img_pad * 2
    img_h = card_h - img_pad * 2

    images = _resolve_phase_images(prj, phase_images, preview_w=img_w, preview_h=img_h)

    y_cursor = 166
    for idx, summary in enumerate(summaries):
        st = summary.stage
        x0, y0 = margin, y_cursor
        x1, y1 = margin + card_w, y_cursor + card_h

        # Soft drop shadow
        draw.rounded_rectangle([x0 + 3, y0 + 5, x1 + 3, y1 + 5], radius=16, fill=(28, 42, 36, 22))
        # Card surface
        draw.rounded_rectangle(
            [x0, y0, x1, y1],
            radius=16,
            fill=(255, 255, 255, 248),
            outline=(212, 222, 217, 255),
            width=2,
        )

        # Left column tint accent strip
        accent_rgb = STAGE_COLORS[st]
        draw.rounded_rectangle(
            [x0, y0, x0 + 9, y1],
            radius=4,
            fill=(*accent_rgb, 255),
        )

        lx = x0 + 28
        ly = y0 + 26
        max_text_w = left_w - 44

        # Forest-green PHASE N: badge pill (directly echoing the reference poster)
        pill_txt = f"PHASE {st}:"
        pill_w = int(draw.textlength(pill_txt, font=f_pill)) + 30
        draw.rounded_rectangle([lx, ly, lx + pill_w, ly + 36], radius=6, fill=(*accent_rgb, 255))
        draw.text((lx + 15, ly + 18), pill_txt, fill=(255, 255, 255, 255), font=f_pill, anchor="lm")

        # Item count chip to the right of the phase pill
        cnt_txt = f"{summary.item_count} item{'s' if summary.item_count != 1 else ''}"
        cnt_w = int(draw.textlength(cnt_txt, font=f_meta)) + 20
        cx0 = lx + pill_w + 10
        draw.rounded_rectangle([cx0, ly + 4, cx0 + cnt_w, ly + 32], radius=14,
                               fill=(235, 243, 238, 255), outline=(196, 214, 204, 255), width=1)
        draw.text((cx0 + cnt_w // 2, ly + 18), cnt_txt, fill=(*accent_rgb, 255), font=f_meta, anchor="mm")

        ly += 52

        # Phase headline
        for line in _wrap_text(draw, STAGE_SHORT_TITLES[st], f_phase_h, max_text_w):
            draw.text((lx, ly), line, fill=(22, 32, 28, 255), font=f_phase_h)
            ly += 31

        # Subtitle
        for line in _wrap_text(draw, summary.subtitle, f_phase_sub, max_text_w):
            draw.text((lx, ly + 2), line, fill=(92, 106, 99, 255), font=f_phase_sub)
            ly += 21

        ly += 12

        # Dimensions callout box
        draw.rounded_rectangle(
            [lx, ly, lx + max_text_w, ly + 54],
            radius=8,
            fill=(243, 247, 244, 255),
            outline=(210, 222, 215, 255),
            width=1,
        )
        draw.text((lx + 12, ly + 10), "STAGE DIMENSIONS", fill=(94, 112, 103, 255), font=_load_font(11, bold=True))
        draw.text((lx + 12, ly + 28), summary.dimensions_text, fill=(28, 52, 42, 255), font=f_dim)
        ly += 68

        # Divider inside left panel
        draw.line([(lx, ly - 4), (lx + max_text_w, ly - 4)], fill=(226, 232, 229, 255), width=1)

        # Bullet list of items in this phase
        draw.text((lx, ly + 4), "INCLUDED IN THIS PHASE", fill=(94, 112, 103, 255), font=_load_font(11, bold=True))
        ly += 26

        if summary.item_labels:
            max_bullets = 6
            shown_labels = summary.item_labels[:max_bullets]
            remaining = len(summary.item_labels) - len(shown_labels)
            for item_lbl in shown_labels:
                if ly > y1 - 36:
                    remaining += 1
                    continue
                # Truncate cleanly if overly long
                clean = item_lbl
                while len(clean) > 4 and draw.textlength(clean, font=f_bullet) > (max_text_w - 22):
                    clean = clean[:-2].rstrip() + "…"
                draw.ellipse([lx + 2, ly + 6, lx + 10, ly + 14], fill=(*accent_rgb, 255))
                draw.text((lx + 18, ly), clean, fill=(40, 50, 46, 255), font=f_bullet)
                ly += 25
            if remaining > 0 and ly <= y1 - 24:
                draw.text((lx + 18, ly), f"+ {remaining} more item{'s' if remaining != 1 else ''}",
                          fill=(102, 116, 110, 255), font=f_meta)
        else:
            draw.text((lx, ly + 4), "No items assigned to this phase yet.",
                      fill=(130, 140, 136, 255), font=f_bullet)

        # Right column: phase preview image framed with rounded corners
        ix0 = x0 + left_w + img_pad
        iy0 = y0 + img_pad
        preview_im = images[st]
        # Mask rounded corners for clean card integration
        mask = Image.new("L", (img_w, img_h), 0)
        ImageDraw.Draw(mask).rounded_rectangle([0, 0, img_w - 1, img_h - 1], radius=12, fill=255)
        poster.paste(preview_im, (ix0, iy0), mask)
        draw.rounded_rectangle(
            [ix0, iy0, ix0 + img_w - 1, iy0 + img_h - 1],
            radius=12,
            outline=(208, 218, 213, 255),
            width=1,
        )

        # Connector chevron between phase cards
        if idx < len(summaries) - 1:
            ax = x0 + left_w // 2
            ay = y1 + card_gap // 2
            draw.ellipse([ax - 13, ay - 13, ax + 13, ay + 13], fill=(36, 66, 53, 255))
            draw.polygon([(ax - 5, ay - 2), (ax + 5, ay - 2), (ax, ay + 5)], fill=(255, 255, 255, 255))

        y_cursor += card_h + card_gap

    # Footer bar
    footer_y = H - 34
    draw.line([(margin, footer_y - 18), (W - margin, footer_y - 18)], fill=(208, 218, 213, 255), width=1)
    p_counts = "  •  ".join(f"Phase {s.stage}: {s.item_count}" for s in summaries)
    draw.text((margin, footer_y), f"PostTerra SketchMapper  |  Construction Staging Guide  ({p_counts})",
              fill=(96, 108, 102, 255), font=f_meta, anchor="lm")
    draw.text((W - margin, footer_y), "All dimensions in metres (m)",
              fill=(96, 108, 102, 255), font=f_meta, anchor="rm")

    poster.save(out, format="PNG")
    return out


# ---------------------------------------------------------------------------
# Self-Contained Interactive HTML Build Guide Exporter
# ---------------------------------------------------------------------------

def _pil_to_data_uri(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def export_build_guide_html(
    prj: Any,
    out_path: str | Path,
    phase_images: dict[int, Any] | None = None,
    title: str = "STEP-BY-STEP BUILD GUIDE",
) -> Path:
    """Export a self-contained HTML construction guide with embedded base64 phase images and checklists."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    summaries = stage_plan(prj)
    images = _resolve_phase_images(prj, phase_images, preview_w=760, preview_h=450)
    overall = summaries[-1]

    safe_title = html.escape((title or "STEP-BY-STEP BUILD GUIDE").strip())
    prj_name = html.escape(str(getattr(prj, "title", "") or "").strip())
    overall_dims = html.escape(overall.dimensions_text)

    cards_html: list[str] = []
    for s in summaries:
        uri = _pil_to_data_uri(images[s.stage])
        if s.item_labels:
            items_li = "\n".join(
                f'          <li><label><input type="checkbox"> <span>{html.escape(lbl)}</span></label></li>'
                for lbl in s.item_labels
            )
        else:
            items_li = '          <li class="empty">No items assigned to this phase yet.</li>'

        cards_html.append(f"""    <section class="phase-card">
      <div class="phase-info">
        <div class="phase-head">
          <span class="phase-pill">PHASE {s.stage}:</span>
          <span class="count-chip">{s.item_count} item{"s" if s.item_count != 1 else ""}</span>
        </div>
        <h2>{html.escape(STAGE_SHORT_TITLES[s.stage])}</h2>
        <p class="subtitle">{html.escape(s.subtitle)}</p>
        <div class="dims-box">
          <div class="dims-label">STAGE DIMENSIONS</div>
          <div class="dims-val">{html.escape(s.dimensions_text)}</div>
        </div>
        <h3>Phase Checklist</h3>
        <ul class="checklist">
{items_li}
        </ul>
      </div>
      <div class="phase-visual">
        <img src="{uri}" alt="{html.escape(s.title)} preview">
      </div>
    </section>""")

    subtitle_line = f"{prj_name} &bull; " if prj_name else ""
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{safe_title}</title>
  <style>
    :root {{
      --forest: #244235;
      --forest-soft: #eaf2ee;
      --border: #d4ded9;
      --text: #1c2622;
      --muted: #5d6c65;
      --bg: #f4f7f5;
      --card: #ffffff;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 28px 20px 44px;
      font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, Roboto, Arial, sans-serif;
      background: linear-gradient(180deg, #f7f9fb 0%, #ebf1ed 100%);
      color: var(--text);
    }}
    .sheet {{
      max-width: 1120px;
      margin: 0 auto;
    }}
    header {{
      text-align: center;
      padding: 16px 12px 24px;
      border-bottom: 2px solid var(--border);
      margin-bottom: 26px;
    }}
    header h1 {{
      margin: 0 0 12px;
      font-size: 2rem;
      letter-spacing: 0.04em;
      text-transform: uppercase;
    }}
    .overall-pill {{
      display: inline-block;
      background: var(--forest);
      color: #f4faf6;
      font-weight: 600;
      font-size: 0.92rem;
      padding: 7px 20px;
      border-radius: 999px;
      letter-spacing: 0.02em;
    }}
    .phase-card {{
      display: grid;
      grid-template-columns: minmax(280px, 360px) 1fr;
      gap: 22px;
      background: var(--card);
      border: 1.5px solid var(--border);
      border-left: 8px solid var(--forest);
      border-radius: 14px;
      padding: 22px;
      margin-bottom: 22px;
      box-shadow: 0 6px 18px rgba(24, 42, 34, 0.06);
      page-break-inside: avoid;
    }}
    .phase-head {{
      display: flex;
      align-items: center;
      gap: 10px;
      margin-bottom: 10px;
    }}
    .phase-pill {{
      background: var(--forest);
      color: #fff;
      font-weight: 700;
      font-size: 0.95rem;
      padding: 5px 12px;
      border-radius: 6px;
      letter-spacing: 0.03em;
    }}
    .count-chip {{
      background: var(--forest-soft);
      color: var(--forest);
      border: 1px solid #c3d6cb;
      font-size: 0.82rem;
      font-weight: 600;
      padding: 3px 10px;
      border-radius: 999px;
    }}
    .phase-info h2 {{
      margin: 4px 0 4px;
      font-size: 1.32rem;
      letter-spacing: 0.02em;
    }}
    .subtitle {{
      margin: 0 0 14px;
      color: var(--muted);
      font-size: 0.92rem;
    }}
    .dims-box {{
      background: #f3f7f4;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 9px 12px;
      margin-bottom: 14px;
    }}
    .dims-label {{
      font-size: 0.72rem;
      font-weight: 700;
      letter-spacing: 0.06em;
      color: var(--muted);
      margin-bottom: 2px;
    }}
    .dims-val {{
      font-size: 0.96rem;
      font-weight: 700;
      color: var(--forest);
    }}
    .phase-info h3 {{
      margin: 10px 0 8px;
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--muted);
    }}
    .checklist {{
      list-style: none;
      padding: 0;
      margin: 0;
    }}
    .checklist li {{
      padding: 4px 0;
      font-size: 0.93rem;
      border-bottom: 1px dashed #e6ece9;
    }}
    .checklist li:last-child {{ border-bottom: none; }}
    .checklist li.empty {{ color: var(--muted); font-style: italic; }}
    .checklist label {{
      display: flex;
      align-items: center;
      gap: 8px;
      cursor: pointer;
    }}
    .checklist input[type="checkbox"]:checked + span {{
      text-decoration: line-through;
      color: var(--muted);
    }}
    .phase-visual {{
      display: flex;
      align-items: center;
      justify-content: center;
      background: #f4f7f9;
      border: 1px solid var(--border);
      border-radius: 10px;
      overflow: hidden;
    }}
    .phase-visual img {{
      width: 100%;
      height: auto;
      display: block;
    }}
    footer {{
      display: flex;
      justify-content: space-between;
      color: var(--muted);
      font-size: 0.84rem;
      padding-top: 12px;
      border-top: 1px solid var(--border);
    }}
    @media (max-width: 780px) {{
      .phase-card {{ grid-template-columns: 1fr; }}
    }}
    @media print {{
      body {{ background: #fff; padding: 0; }}
      .phase-card {{ box-shadow: none; }}
    }}
  </style>
</head>
<body>
  <main class="sheet">
    <header>
      <h1>{safe_title}</h1>
      <div class="overall-pill">{subtitle_line}OVERALL: {overall_dims} &bull; {overall.cumulative_count} ITEM{"S" if overall.cumulative_count != 1 else ""}</div>
    </header>
{chr(10).join(cards_html)}
    <footer>
      <span>Generated by PostTerra SketchMapper &mdash; Step-by-Step Build Stages</span>
      <span>All dimensions in metres (m)</span>
    </footer>
  </main>
</body>
</html>
"""
    out.write_text(doc, encoding="utf-8")
    return out
