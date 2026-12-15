"""The floor-plan detection pipeline: picture in, :class:`~postterra_sketchmapper.planpic.model.Plan` out.

Runs the full offline pipeline from :mod:`picture` through :mod:`straighten`, :mod:`walls`, :mod:`openings` and
:func:`~postterra_sketchmapper.planpic.model.rooms_from`. No Qt here.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import shapely

from . import openings as _openings
from . import picture as _picture
from . import straighten as _straighten
from . import walls as _walls
from .model import DEFAULT_WALL_M, Plan, Scale, rooms_from

MIN_WALLS = 3  # fewer walls than this means the picture does not hold a readable floor plan
MIN_PLAN_LEN_SHARE = 1.2  # without any room, total wall length must reach this * long side to count as a floor plan
NO_WALLS_MSG = (
    "No walls found in this picture. Is it a floor plan? "
    "Try a clearer picture, or move the Wall darkness slider."
)


@dataclass
class Settings:
    """Knobs for :func:`convert`: darkness threshold override (None = automatic), whether to straighten perspective
    and tilt, and the wall thickness in metres used for the initial guessed scale."""

    threshold: float | None = None
    straighten: bool = True
    wall_m: float = DEFAULT_WALL_M


def convert(source, settings: Settings | None = None) -> Plan:
    """Turn a floor-plan picture (path or array) into a :class:`Plan` of walls, openings and rooms."""
    cfg = settings if settings is not None else Settings()
    if cfg.wall_m <= 0:
        raise ValueError("The wall thickness in metres must be more than zero.")

    rgb = _picture.load(source)
    st0 = _picture.strokes(rgb, threshold=cfg.threshold)

    if cfg.straighten:
        warped = _straighten.straighten(rgb, st0)
        out_rgb = warped.rgb
        outside = warped.outside
        H = warped.H
        straighten_note = warped.note
        # Re-threshold the straightened picture with the same threshold (and illumination normalisation when active);
        # keep the warped outside mask (Ruling R3).
        mask = _picture.stroke_mask(out_rgb, st0)
    else:
        out_rgb = rgb
        outside = st0.outside
        H = np.eye(3, dtype=np.float64)
        straighten_note = ""
        mask = st0.mask

    T = _walls.typical_thickness(mask)
    found_walls = _walls.find_walls(mask, T) if T > 0 else []
    if len(found_walls) < MIN_WALLS:
        raise ValueError(NO_WALLS_MSG)

    # When hollow/double-line CAD walls were consolidated into solid walls, use their true wall thickness for scale.
    wall_T = float(np.median([w.thickness for w in found_walls]))
    if wall_T > 1.5 * T:
        T = wall_T

    scale = Scale.from_thickness(T, cfg.wall_m, guessed=True)
    found_openings = _openings.find_openings(found_walls, out_rgb, mask, outside, scale)

    wall_bounds = shapely.union_all([w.polygon() for w in found_walls]).bounds
    origin_px = (float(wall_bounds[0]), float(wall_bounds[3]))  # left edge, bottom edge (y down) -> metres (0, 0)

    found_rooms = rooms_from(found_walls, found_openings, outside, scale)
    long_side = float(max(out_rgb.shape[:2]))
    total_wall_len = sum(w.length for w in found_walls)
    if not found_rooms and total_wall_len < MIN_PLAN_LEN_SHARE * long_side:
        raise ValueError(NO_WALLS_MSG)

    doors = sum(1 for o in found_openings if o.kind == "door")
    windows = sum(1 for o in found_openings if o.kind == "window")
    notes: list[str] = []
    if straighten_note:
        notes.append(straighten_note)
    notes.append(f"Scale is a guess (walls {cfg.wall_m:.2f} m thick): type a length you know.")
    notes.append(f"Found {len(found_walls)} walls, {doors} doors, {windows} windows, {len(found_rooms)} rooms.")

    return Plan(
        walls=found_walls,
        openings=found_openings,
        rooms=found_rooms,
        scale=scale,
        thickness=T,
        origin_px=origin_px,
        picture=out_rgb,
        outside=outside,
        homography=H,
        notes=notes,
    )
