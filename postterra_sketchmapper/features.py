"""Switches for features that are still being built (docs/superpowers/specs/2026-12-11-five-features-design.md).

Every update is published to installed copies minutes after it is committed, so a feature that isn't finished stays
hidden: its menus, tools and keys only appear when :func:`enabled` says so. A feature is on when its default below
is True (set as the last step of its final review), or when the environment variable ``POSTTERRA_FEATURES`` lists
its name or ``all`` (comma separated), e.g. ``POSTTERRA_FEATURES=sheets,survey``.
"""
from __future__ import annotations

import os

# name -> on for everyone; each feature's session flips its own entry once its final review is clean
DEFAULTS: dict[str, bool] = {
    "skp_open": True,  # older .skp files (2013-2020) and Save as SKP without the SketchUp SDK (OpenSKP)
    "sheets": True,  # drawing sheets: plan, section, elevation, site plan, long profile to PDF and DXF
    "survey": True,  # survey points, ground from points or a height map, contours, path and long profile
    "rooms": True,  # Room tool, room labels and Wall pull
    "speed": True,  # component copies share geometry; disk cache for imported GDBs and project pictures
    "floorplan": False,  # floor plan from a picture: walls, doors, windows and rooms to DXF and the 3D model
}
NAMES = tuple(DEFAULTS)


def _wanted() -> set[str]:
    raw = os.environ.get("POSTTERRA_FEATURES", "")
    return {w.strip().lower() for w in raw.replace(";", ",").split(",") if w.strip()}


def enabled(name: str) -> bool:
    """Whether feature *name* (one of :data:`NAMES`) is switched on; an unknown name is a programming error."""
    if name not in DEFAULTS:
        raise KeyError(f"unknown feature {name!r}; known: {', '.join(NAMES)}")
    wanted = _wanted()
    return DEFAULTS[name] or "all" in wanted or name in wanted
