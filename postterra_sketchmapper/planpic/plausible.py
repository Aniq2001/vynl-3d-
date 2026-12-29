"""Does what was found look like a floor plan at all, or is the picture a photo of something else?

Three signs tell them apart: nearly every thick stroke of a plan is a wall, a plan's walls end at other walls (or at a
door or window), and they close off rooms. A real plan can fail one of them (filled furniture, a black title block, an
open gallery), so one weak sign only says "check the result"; a picture is refused when all of them fail badly.
No Qt here.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

DOUBT_NOTE = "This doesn't look much like a floor plan: check the result."

DOUBT_WALL_SHARE = 0.60      # in doubt when less than this share of the thick strokes became walls
DOUBT_JOINED_SHARE = 0.60    # ... or less than this share of the wall ends (by wall length) meets something
REFUSE_JOINED_SHARE = 0.40   # refused when hardly any end meets anything, in doubt about the walls, and no closed room
SCRAPS_WALL_SHARE = 0.15     # refused when the walls are next to nothing of the thick strokes
SCRAPS_MIN_WALLS = 250       # ... and yet there are hundreds of them: scraps of a busy photo
JOINED_PX = 4.0              # a wall's end this close to another body meets it


def wall_share(mask: np.ndarray, walls: list, T: float) -> float:
    """How much of the picture's thick strokes (at least half as thick as a wall) the found walls cover, 0 to 1."""
    size = max(1, int(round(T / 2.0)))
    thick = ndimage.maximum_filter(ndimage.minimum_filter(np.asarray(mask, dtype=np.uint8), size), size) > 0
    total = int(thick.sum())
    if total == 0:
        return 1.0
    covered = np.zeros(thick.shape, dtype=bool)
    for x0, y0, x1, y1 in _boxes(walls):
        covered[max(0, int(np.floor(y0))):max(0, int(np.ceil(y1))),
                max(0, int(np.floor(x0))):max(0, int(np.ceil(x1)))] = True
    return float((thick & covered).sum()) / total


def joined_share(walls: list, openings: list) -> float:
    """The share of the walls' ends that meet another wall or an opening, each counted with its wall's length."""
    boxes = _boxes([*walls, *openings])
    met = total = 0.0
    for k, w in enumerate(walls):
        for x, y in ((w.x0, w.y0), (w.x1, w.y1)):
            dx = np.maximum(np.maximum(boxes[:, 0] - x, x - boxes[:, 2]), 0.0)
            dy = np.maximum(np.maximum(boxes[:, 1] - y, y - boxes[:, 3]), 0.0)
            near = np.hypot(dx, dy) <= JOINED_PX
            near[k] = False  # not the wall itself
            met += w.length * bool(near.any())
            total += w.length
    return met / total if total else 0.0


def only_scraps(share: float, walls: list) -> bool:
    """True for the hundreds of tiny "walls" a busy photo gives (looked at before the openings: they'd take long)."""
    return share < SCRAPS_WALL_SHARE and len(walls) > SCRAPS_MIN_WALLS


def judge(share: float, walls: list, openings: list, rooms: list) -> str:
    """``"plan"``, ``"doubt"`` (accept it with :data:`DOUBT_NOTE`) or ``"refuse"``. *share* is :func:`wall_share`."""
    joined = joined_share(walls, openings)
    closed = any(r.closed for r in rooms)
    if share < DOUBT_WALL_SHARE and joined < REFUSE_JOINED_SHARE and not closed:
        return "refuse"
    if share < DOUBT_WALL_SHARE or joined < DOUBT_JOINED_SHARE or not closed:
        return "doubt"
    return "plan"


def _boxes(items: list) -> np.ndarray:
    """``[x0, y0, x1, y1]`` of the bodies of walls or openings, one row each."""
    rows = []
    for w in items:
        half = w.thickness / 2.0
        grow_x, grow_y = (0.0, half) if w.horizontal else (half, 0.0)
        rows.append((min(w.x0, w.x1) - grow_x, min(w.y0, w.y1) - grow_y,
                     max(w.x0, w.x1) + grow_x, max(w.y0, w.y1) + grow_y))
    return np.array(rows, dtype=float).reshape(-1, 4)
