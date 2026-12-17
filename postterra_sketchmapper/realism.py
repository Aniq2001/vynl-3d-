"""What a project keeps of the more lifelike look: ``project.realism``, a dict of plain values saved in project.json.
It is replaced by a new dict, never changed in place (undo keeps the old one). No Qt here.

    "shadow": {"everywhere": bool, "strength": 0..100}     the sun's shadow on everything (view_shade.py)
    "no_cast": ["building:3", "model:7"]                   these throw no shadow
    "sky": {"picture": a file or "ready:Clear day", "turn": degrees, "light": bool, "show": bool}   (sky_picture.py)
    "edges": {...}                                         how the lines are drawn (edge_looks.py)
    "photos": [...]                                        matched photos (match_photo.py)

A key that is missing means: the usual way.
"""
from __future__ import annotations

import math

SHADOW = {"everywhere": True, "strength": 100}


def number(value, default: float, lo: float, hi: float) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError, OverflowError):
        return float(default)
    return float(min(hi, max(lo, v))) if math.isfinite(v) else float(default)


def clean_shadow(raw) -> dict:
    raw = raw if isinstance(raw, dict) else {}
    return {"everywhere": raw.get("everywhere", True) is not False,
            "strength": int(round(number(raw.get("strength"), 100, 0, 100)))}


def clean(raw) -> dict:
    """A realism dict from a file: only what is understood, so a damaged file cannot stop the app."""
    from . import edge_looks, match_photo, sky_picture

    raw = raw if isinstance(raw, dict) else {}
    out = {}
    shadow = clean_shadow(raw.get("shadow"))
    if shadow != SHADOW:
        out["shadow"] = shadow
    off = raw.get("no_cast")
    off = sorted({str(k) for k in off if isinstance(k, str) and ":" in k}) if isinstance(off, list) else []
    if off:
        out["no_cast"] = off
    sky = sky_picture.clean_sky(raw.get("sky"))
    if sky is not None:
        out["sky"] = sky
    edges = edge_looks.clean_edges(raw.get("edges"))
    if edges != edge_looks.PLAIN:
        out["edges"] = edges
    photos = [p for p in map(match_photo.clean_photo, raw.get("photos") if isinstance(raw.get("photos"), list) else ())
              if p is not None]
    if photos:
        out["photos"] = photos
    return out


def get(project) -> dict:
    return getattr(project, "realism", None) or {}


def put(project, checkpoint: bool = True, **parts) -> dict:
    """Change some keys (None takes one away) as one undo step."""
    new = {k: v for k, v in {**get(project), **parts}.items() if v is not None}
    new = clean(new)
    if new == get(project):
        return new
    if checkpoint:
        project.checkpoint()
    project.realism = new
    return new
