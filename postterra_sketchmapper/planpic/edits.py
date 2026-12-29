"""The geometry behind the edits by hand: where a drawn wall goes, which wall a drawn door is cut into, whether an
opening still has wall at both its ends, and which room keeps which name after a change.

:class:`~postterra_sketchmapper.planpic.model.Plan` calls these; everything is in straightened-picture pixels, and
walls and openings are only read (both are horizontal or vertical centre lines with a thickness). No Qt here.
"""
from __future__ import annotations

import numpy as np

SNAP_T = 1.5            # a drawn wall's end this many thicknesses from a crossing wall goes to its centre line
SNAP_MIN_PX = 12.0      # ... and at least this many pixels from it
CONTINUES_T = 10.0      # a drawn wall continues a wall on the same line up to this many thicknesses away (a doorway)
PICK_MIN_PX = 6.0       # a door drawn this close beside a wall is still cut into it
HOLD_PX = 4.0           # an opening's end this close to a wall's body is held by it


def span(item) -> tuple[float, float, float]:
    """``(start, end, position across)`` of a wall's or an opening's centre line."""
    if item.horizontal:
        return min(item.x0, item.x1), max(item.x0, item.x1), item.y0
    return min(item.y0, item.y1), max(item.y0, item.y1), item.x0


def snap_wall(a: tuple, b: tuple, thickness: float, walls: list, openings: list) -> tuple[bool, float, float, float]:
    """Where a wall drawn from *a* to *b* goes: ``(horizontal, start, end, position across)``.

    It is made horizontal or vertical by the larger extent. A line within half a thickness of a wall it continues goes
    onto that wall's line (and meets its end); an end near a crossing wall (or the door or window in one) goes to that
    wall's centre line, so a wall drawn a little short still closes the room.
    """
    horiz = abs(b[0] - a[0]) >= abs(b[1] - a[1])
    along, across = (0, 1) if horiz else (1, 0)
    lo, hi = sorted((float(a[along]), float(b[along])))
    pos = (a[across] + b[across]) / 2.0
    reach = max(SNAP_T * thickness, SNAP_MIN_PX)

    same = [span(w) for w in walls if w.horizontal == horiz]
    near = [(max(w0 - hi, lo - w1, 0.0), abs(p - pos), p) for w0, w1, p in same if abs(p - pos) <= thickness / 2.0]
    near = [n for n in near if n[0] <= CONTINUES_T * thickness]
    if near:
        pos = min(near)[2]
    line = [(w0, w1) for w0, w1, p in same if abs(p - pos) <= 0.5]

    # Each end's choices: (how far, how far from the centre line, where to, the crossing wall it is).
    crossing = []
    for k, c in enumerate((*walls, *openings)):
        c0, c1, p = span(c)
        if c.horizontal != horiz and max(c0 - pos, pos - c1) <= thickness / 2.0:
            crossing.append((k, p, c.thickness / 2.0))

    def _best(end: float, ends: list[float]) -> tuple | None:
        found = [(max(abs(end - p) - half, 0.0), abs(end - p), p, k) for k, p, half in crossing]
        found += [(abs(end - e), abs(end - e), e, None) for e in ends]
        return min((f for f in found if f[0] <= reach), key=lambda f: f[:2], default=None)

    at_lo, at_hi = _best(lo, [w1 for _, w1 in line]), _best(hi, [w0 for w0, _ in line])
    if at_lo is not None and at_hi is not None and at_lo[3] is not None and at_lo[3] == at_hi[3]:
        if at_lo[1] <= at_hi[1]:  # both ends near the same wall: only the nearer one goes to it
            at_hi = None
        else:
            at_lo = None
    return horiz, lo if at_lo is None else at_lo[2], hi if at_hi is None else at_hi[2], pos


def _gap_to_body(x: float, y: float, w) -> float:
    """How far a point is from a wall's body (0 inside it)."""
    w0, w1, p = span(w)
    u, v = (x, y) if w.horizontal else (y, x)
    du, dv = max(w0 - u, u - w1, 0.0), max(abs(v - p) - w.thickness / 2.0, 0.0)
    return (du * du + dv * dv) ** 0.5


def wall_for_opening(a: tuple, b: tuple, walls: list, shortest: tuple[float, float]) -> tuple | None:
    """The wall a door or window drawn from *a* to *b* is cut into, as ``(wall, start, end)`` clipped to that wall.

    *shortest* is the smallest opening in pixels along x and along y; None when no wall is near enough or the piece
    of it is shorter. The wall the drag runs along comes before one it only touches (at a junction).
    """
    drag_horiz = abs(b[0] - a[0]) >= abs(b[1] - a[1])
    best = None
    for w in walls:
        w0, w1, p = span(w)
        i = 0 if w.horizontal else 1
        lo, hi = max(min(a[i], b[i]), w0), min(max(a[i], b[i]), w1)
        if hi - lo < max(shortest[i], 1e-6):
            continue
        c0, c1 = sorted((a[1 - i], b[1 - i]))
        off = max(c0 - p, p - c1, 0.0)  # from the drag to the wall's centre line
        parallel = w.horizontal == drag_horiz
        beside = max(w.thickness / 2.0, PICK_MIN_PX) if parallel else 0.0
        if off > w.thickness / 2.0 + beside:
            continue
        key = (not parallel, off, lo - hi)
        if best is None or key < best[0]:
            best = (key, (w, lo, hi))
    return None if best is None else best[1]


def held(opening, walls: list) -> bool:
    """True when there is wall at both ends of an opening: a wall's end on its line, or the side of a crossing one."""
    ends = ((opening.x0, opening.y0), (opening.x1, opening.y1))
    return all(any(_gap_to_body(x, y, w) <= HOLD_PX for w in walls) for x, y in ends)


def carry_lengths(lengths: list, old_H, new_H) -> list:
    """The known lengths ``(a, b, metres)`` moved from one straightened picture to another of the same original: their
    end points go back through the old homography (original to straightened pixels) and on through the new one."""
    move = np.asarray(new_H, dtype=float) @ np.linalg.inv(np.asarray(old_H, dtype=float))

    def _moved(q: tuple) -> tuple[float, float]:
        x, y, w = move @ np.array([q[0], q[1], 1.0])
        return float(x / w), float(y / w)

    return [(_moved(a), _moved(b), metres) for a, b, metres in lengths]


def keep_names(old: list, new: list) -> tuple[list, list]:
    """Give the rooms in *new* the names of the rooms in *old* they come from, each old name once.

    A new room holding an old room's label point comes first, when it is also the biggest part of that room; then the
    largest overlaps. So the bigger part of a divided room keeps its name, and joined rooms take the bigger one's.
    Returns the new rooms left without a name and the old rooms whose name was not used.
    """
    from shapely.geometry import Point

    pairs = []
    for i, o in enumerate(old):
        shared = [o.polygon.intersection(r.polygon).area for r in new]
        label = Point(o.label_point())
        for j, area in enumerate(shared):
            if area > 0.0:
                first = area >= max(shared) and new[j].polygon.covers(label)
                pairs.append((not first, -area, i, j))
    used_old, used_new = set(), set()
    for _, _, i, j in sorted(pairs):
        if i not in used_old and j not in used_new:
            new[j].name = old[i].name
            used_old.add(i)
            used_new.add(j)
    return ([r for j, r in enumerate(new) if j not in used_new], [o for i, o in enumerate(old) if i not in used_old])
