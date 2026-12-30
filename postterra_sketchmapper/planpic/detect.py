"""The floor-plan detection pipeline: picture in, :class:`~postterra_sketchmapper.planpic.model.Plan` out.

Runs the full offline pipeline from :mod:`picture` through :mod:`straighten`, :mod:`walls`, :mod:`openings` and
:func:`~postterra_sketchmapper.planpic.model.rooms_from`. No Qt here.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import shapely

from . import openings as _openings
from . import picture as _picture
from . import plausible as _plausible
from . import straighten as _straighten
from . import walls as _walls
from .model import DEFAULT_WALL_M, DOOR_M, Plan, Scale, Wall, rooms_from

MIN_WALLS = 3  # fewer walls than this means the picture does not hold a readable floor plan
MIN_PLAN_LEN_SHARE = 1.2  # without any room, total wall length must reach this * long side to count as a floor plan
MIN_PLAN_M = 5.0  # doors are looked for as if the plan were at least this long (very thick walls: 0.20 m is too little)
GUESS_NOTE = "Scale is a guess"  # how the note about a guessed scale starts
NO_WALLS_MSG = (
    "No walls found in this picture. Is it a floor plan? "
    "Try a clearer picture, or move the Wall darkness slider and press Find again."
)
MIN_DOOR_M = 0.45  # no door is narrower
FAINT_SHARE = 0.2  # how far from the walls' darkness to the paper's the lighter level for faint thin walls is


@dataclass
class Settings:
    """Knobs for :func:`convert`: darkness threshold override (None = automatic), whether to straighten perspective
    and tilt, and the typical wall thickness in metres when the user knows it (None = the scale is guessed, from the
    ordinary doors or else from 0.20 m walls)."""

    threshold: float | None = None
    straighten: bool = True
    wall_m: float | None = None


def _lighter(st: _picture.Strokes) -> _picture.Strokes:
    """*st* with a lighter threshold: part of the way from the walls' level to the paper's (walls.find_walls)."""
    paper = float(np.median(st.gray[~st.outside])) if (~st.outside).any() else 255.0
    return replace(st, threshold=st.threshold + FAINT_SHARE * max(0.0, paper - st.threshold))


def convert(source, settings: Settings | None = None) -> Plan:
    """Turn a floor-plan picture (path or array) into a :class:`Plan` of walls, openings and rooms."""
    cfg = settings if settings is not None else Settings()
    if cfg.wall_m is not None and cfg.wall_m <= 0:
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
        faint = _picture.stroke_mask(out_rgb, _lighter(st0))
    else:
        out_rgb = rgb
        outside = st0.outside
        H = np.eye(3, dtype=np.float64)
        straighten_note = ""
        mask = st0.mask
        faint = _picture.stroke_mask(out_rgb, _lighter(st0))

    T = _walls.typical_thickness(mask)
    found_walls = _walls.find_walls(mask, T, faint) if T > 0 else []
    if len(found_walls) < MIN_WALLS and T > _walls.MAX_RUN_PX:  # the thick strokes were no walls: try the thinner ones
        T = _walls.typical_thickness(mask, big=False)
        found_walls = _walls.find_walls(mask, T) if T > 0 else []
    share = _plausible.wall_share(mask, found_walls, T)
    if len(found_walls) < MIN_WALLS or _plausible.only_scraps(share, found_walls):
        raise ValueError(NO_WALLS_MSG)

    # When hollow/double-line CAD walls were consolidated into solid walls, use their true wall thickness for scale.
    wall_T = float(np.median([w.thickness for w in found_walls]))
    if wall_T > 1.5 * T:
        T = wall_T

    wall_bounds = shapely.union_all([w.polygon() for w in found_walls]).bounds
    origin_px = (float(wall_bounds[0]), float(wall_bounds[3]))  # left edge, bottom edge (y down) -> metres (0, 0)

    if cfg.wall_m is not None:
        scale = search = Scale.from_thickness(T, cfg.wall_m, guessed=False)
    else:
        scale = Scale.from_thickness(T, DEFAULT_WALL_M, guessed=True)
        longest = max(wall_bounds[2] - wall_bounds[0], wall_bounds[3] - wall_bounds[1])
        search = scale if longest * scale.sx >= MIN_PLAN_M else Scale(MIN_PLAN_M / longest, MIN_PLAN_M / longest)
    kept_walls = list(found_walls)  # (find_openings takes the dark windows out of them)
    found_openings = _openings.find_openings(kept_walls, out_rgb, mask, outside, search)
    if _walls.close_small_gaps(found_walls, found_openings, T):  # what is outside depends on them
        found_openings = _openings.find_openings(found_walls, out_rgb, mask, outside, search)
    else:
        found_walls = kept_walls
    outside = _openings.closed_outside(found_walls, found_openings, outside)

    guess = f"walls taken as {DEFAULT_WALL_M:.2f} m thick"
    if cfg.wall_m is None:
        by_doors = Scale.from_doors(found_openings, T)
        if by_doors is not None:
            scale, guess = by_doors, f"ordinary doors taken as {DOOR_M:.2f} m wide"
            for o in [o for o in found_openings if o.kind == "door" and not o.exterior
                      and o.width * scale.sx < MIN_DOOR_M]:  # a break in a line, at the size the doors gave
                found_openings.remove(o)
                found_walls.append(Wall(o.x0, o.y0, o.x1, o.y1, o.thickness))
    found_rooms = rooms_from(found_walls, found_openings, outside, scale)
    long_side = float(max(out_rgb.shape[:2]))
    total_wall_len = sum(w.length for w in found_walls)
    if not found_rooms and total_wall_len < MIN_PLAN_LEN_SHARE * long_side:
        raise ValueError(NO_WALLS_MSG)
    verdict = _plausible.judge(share, found_walls, found_openings, found_rooms)
    if verdict == "refuse":
        raise ValueError(NO_WALLS_MSG)

    doors = sum(1 for o in found_openings if o.kind == "door")
    windows = sum(1 for o in found_openings if o.kind == "window")
    notes: list[str] = [_plausible.DOUBT_NOTE] if verdict == "doubt" else []
    if straighten_note:
        notes.append(straighten_note)
    if scale.guessed:
        notes.append(f"{GUESS_NOTE} ({guess}): measure a length you know.")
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
