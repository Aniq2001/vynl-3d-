"""Saved looks: how the 3D view is drawn (face style, edges, background, fog, shadows, soft shading, watermark ...) kept
under a name, for this user. Nothing here touches the design's shapes or materials. No Qt here.

A look is a plain dict, always put through :func:`clean_look`, so a damaged or newer settings file can never stop the
app: unknown values become the usual ones.
"""
from __future__ import annotations

import json
import re

from . import edge_looks
from .lighting import DEFAULT_LIGHTING_PRESET, normalize_lighting_preset
from .soft_shading import DEFAULT_STRENGTH, clean_strength
from .view_mark import clean_mark

FACE_STYLES = ("textured", "shaded", "mono", "hidden", "wire", "xray")
COLOURS = ("bottom", "top", "ground", "grid", "edges", "faces")  # a look's own colours; None: the theme's
MAX_NAME = 60
MAX_LOOKS = 200
_HEX = re.compile(r"#[0-9a-fA-F]{6}\Z")


class LookError(ValueError):
    """A saved look cannot be kept, renamed or used; the text says why."""


def _hex(value) -> str | None:
    if isinstance(value, str) and _HEX.match(value.strip()):
        return value.strip().lower()
    return None


def _fog(raw) -> dict:
    raw = raw if isinstance(raw, dict) else {}

    def number(key, default, lo, hi):
        try:
            v = float(raw.get(key, default))
        except (TypeError, ValueError):
            return default
        return min(hi, max(lo, v)) if v == v else default

    start, end = number("start", 25.0, 0.0, 500.0), number("end", 180.0, 1.0, 1000.0)
    try:
        colour = [min(255, max(0, int(c))) for c in raw.get("color", ())][:3]
    except (TypeError, ValueError, OverflowError):
        colour = []
    return {"enabled": raw.get("enabled") is True, "start": start, "end": max(end, min(1000.0, start + 1.0)),
            "use_bg": raw.get("use_bg", True) is not False, "color": colour if len(colour) == 3 else [210, 222, 234]}


def clean_look(raw) -> dict:
    raw = raw if isinstance(raw, dict) else {}
    face = raw.get("face_style")
    lighting = normalize_lighting_preset(raw.get("lighting"))
    colours = raw.get("colours") if isinstance(raw.get("colours"), dict) else {}
    colours = {k: _hex(colours.get(k)) for k in COLOURS}
    if colours["bottom"] is None or lighting != DEFAULT_LIGHTING_PRESET:  # a lighting preset brings its own sky
        colours["bottom"] = colours["top"] = None
    elif colours["top"] is None:
        colours["top"] = colours["bottom"]
    shade = raw.get("soft_shading") if isinstance(raw.get("soft_shading"), dict) else {}
    return {"face_style": face if face in FACE_STYLES else "textured", "edges": raw.get("edges", True) is not False,
            "back_edges": raw.get("back_edges") is True, "colours": colours, "lighting": lighting,
            "fog": _fog(raw.get("fog")), "shadows": raw.get("shadows") is True,
            "soft_shading": {"on": shade.get("on") is True,
                             "strength": clean_strength(shade.get("strength", DEFAULT_STRENGTH))},
            "mark": clean_mark(raw.get("mark")), "lines": edge_looks.clean_edges(raw.get("lines"))}


def _ready(**parts) -> dict:
    return clean_look(parts)


READY = {
    "Plain white": _ready(face_style="mono", edges=True, soft_shading={"on": True, "strength": 45}, colours={
        "bottom": "#ffffff", "top": "#ffffff", "ground": "#ffffff", "grid": "#e9ebed", "edges": "#3a3f45"}),
    "Blueprint": _ready(face_style="hidden", edges=True, back_edges=True, colours={
        "bottom": "#173f70", "top": "#1b4a82", "ground": "#1a457a", "grid": "#3f6ea6", "edges": "#f2f7ff",
        "faces": "#215590"}),
    "Sketch paper": _ready(face_style="hidden", edges=True, colours={
        "bottom": "#f1e9d6", "top": "#faf6ec", "ground": "#efe7d3", "grid": "#ddd2b8", "edges": "#4a4038",
        "faces": "#fdf9ef"}),
    "Night": _ready(face_style="textured", edges=False, lighting="Evening Dusk",
                    soft_shading={"on": True, "strength": 40},
                    colours={"ground": "#2a3342", "grid": "#3c485c"}),
}


def clean_name(name) -> str:
    name = " ".join(str(name or "").split())
    if not name:
        raise LookError("Give the look a name.")
    if len(name) > MAX_NAME:
        raise LookError(f"That name is too long: use at most {MAX_NAME} letters.")
    return name


class LookBook:
    """The ready looks and the user's own, in the order they were made. *load* and *save* read and write one text (the
    window gives the app's settings)."""

    def __init__(self, load=lambda: "", save=lambda text: None):
        self._save = save
        self.own: dict[str, dict] = {}
        try:
            rows = json.loads(load() or "[]")
        except (TypeError, ValueError):
            rows = []
        for row in rows if isinstance(rows, list) else []:
            try:
                name = clean_name(row["name"])
            except (TypeError, KeyError, LookError):
                continue
            if self.find(name) is None and len(self.own) < MAX_LOOKS:
                self.own[name] = clean_look(row.get("look"))

    def _keep(self) -> None:
        self._save(json.dumps([{"name": n, "look": look} for n, look in self.own.items()], ensure_ascii=False))

    def names(self) -> list[str]:
        return [*READY, *self.own]

    def find(self, name) -> str | None:
        """The look's name as it is kept (capitals don't matter), or None."""
        low = " ".join(str(name or "").split()).lower()
        return next((n for n in self.names() if n.lower() == low), None)

    def get(self, name) -> dict:
        found = self.find(name)
        if found is None:
            raise LookError(f"There is no look called “{name}”. There are: {', '.join(self.names())}.")
        return clean_look(READY.get(found) or self.own[found])

    def _own(self, name, doing: str) -> str:
        found = self.find(name)
        if found is None:
            raise LookError(f"There is no look called “{name}”.")
        if found in READY:
            raise LookError(f"“{found}” comes with the app and cannot be {doing}. Save the look under a name of your "
                            "own instead.")
        return found

    def add(self, name, look) -> str:
        name = clean_name(name)
        if self.find(name) is not None:
            raise LookError(f"There is already a look called “{self.find(name)}”. Use Update to change it, or "
                            "another name.")
        if len(self.own) >= MAX_LOOKS:
            raise LookError(f"You have {MAX_LOOKS} looks already. Delete one first.")
        self.own[name] = clean_look(look)
        self._keep()
        return name

    def update(self, name, look) -> str:
        found = self._own(name, "changed")
        self.own[found] = clean_look(look)
        self._keep()
        return found

    def rename(self, old, new) -> str:
        found, new = self._own(old, "renamed"), clean_name(new)
        taken = self.find(new)
        if taken is not None and taken != found:
            raise LookError(f"There is already a look called “{taken}”.")
        self.own = {new if n == found else n: look for n, look in self.own.items()}
        self._keep()
        return new

    def delete(self, name) -> str:
        found = self._own(name, "deleted")
        del self.own[found]
        self._keep()
        return found
