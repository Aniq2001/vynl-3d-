"""Rows of copies that stay editable (no Qt): Copy Along Path and the Array keep what they were made from and with, in
``panel_data["rows"]``, so the number, the spacing or the path can be changed later. Changing a row makes its copies
again from the first one, in one undo step.

A row: {"id": n, "kind": "path" | "grid" | "polar", "from": members, "made": members, "per": {"b", "m", "g"},
        "at": [x, y, z], ...settings}
members: {"b": building ids, "m": model ids, "g": group ids} - a copy that is a whole group is kept as the group, because
         what is in a component copy gets other numbers when the component is edited
per:     how many of each kind make one copy
at:      where the first copy stood when it was made, so a row that was moved as a whole keeps its new place; None when
         the first copy was deleted
path:    "path": points, "closed", "turn", and "count" or "spacing"
grid:    "rows", "cols", "dx", "dy"          polar: "count", "centre", "angle"
"""
from __future__ import annotations

import math

import numpy as np

from . import door_holes

KINDS = {"path": "Copies along a path", "grid": "Array in rows and columns", "polar": "Array in a circle"}
MOST = 5000  # copies of one row


# ---------------------------------------------------------------------------------------------- reading
def _ids(v) -> list:
    return [int(i) for i in v if isinstance(i, (int, float)) and not isinstance(i, bool) and math.isfinite(i)] \
        if isinstance(v, (list, tuple)) else []


def _numbers(v, n) -> list | None:
    try:
        a = np.asarray(v, float)
    except (TypeError, ValueError):
        return None
    return a.tolist() if a.shape == (n,) and np.isfinite(a).all() else None


def _settings(kind, raw) -> dict | None:
    """The settings of a row, or None when they make no sense."""
    def whole(key, lo):
        v = raw.get(key)
        ok = isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and lo <= v <= MOST
        return int(v) if ok else None

    if kind == "path":
        path = [_numbers(p, 3) for p in raw["path"]] if isinstance(raw.get("path"), (list, tuple, np.ndarray)) else []
        if len(path) < 2 or None in path:
            return None
        out = {"path": path, "closed": raw.get("closed") is True, "turn": raw.get("turn", True) is not False}
        step = raw.get("spacing")
        if isinstance(step, (int, float)) and not isinstance(step, bool) and math.isfinite(step) and step > 0:
            return {**out, "spacing": float(step)}
        n = whole("count", 1)
        return None if n is None else {**out, "count": n}
    if kind == "grid":
        rows, cols, d = whole("rows", 1), whole("cols", 1), _numbers([raw.get("dx"), raw.get("dy")], 2)
        return None if rows is None or cols is None or d is None or rows * cols > MOST else {
            "rows": rows, "cols": cols, "dx": d[0], "dy": d[1]}
    if kind == "polar":
        n, c, a = whole("count", 2), _numbers(raw.get("centre"), 2), _numbers([raw.get("angle")], 1)
        return None if n is None or c is None or a is None or not a[0] else {"count": n, "centre": c, "angle": a[0]}
    return None


def clean_row(raw) -> dict | None:
    """A row from a file, or None."""
    if not isinstance(raw, dict) or not isinstance(raw.get("id"), int) or not isinstance(raw.get("kind"), str):
        return None
    s = _settings(raw["kind"], raw)
    who = [raw.get(k) for k in ("from", "made")]
    if s is None or not all(isinstance(w, dict) for w in who):
        return None
    src, made = ({k: _ids(w.get(k)) for k in "bmg"} for w in who)
    per = _numbers([raw["per"].get(k) for k in "bmg"], 3) if isinstance(raw.get("per"), dict) else None
    if not any(made.values()) or per is None or min(per) < 0 or not any(per):
        return None
    return {"id": raw["id"], "kind": raw["kind"], "from": src, "made": made,
            "per": {k: int(n) for k, n in zip("bmg", per)}, "at": _numbers(raw.get("at"), 3), **s}


# ---------------------------------------------------------------------------------------------- who is in a row
def _members(prj, bids, mids) -> dict:
    """The items with whole groups as groups."""
    bids, mids = set(bids or ()), set(mids or ())
    inside = prj.groups_within(bids, mids) if prj.groups else []
    top = [g for g in inside if prj.group(g).parent not in inside]
    for g in top:
        b, m = prj.group_items(g)
        bids -= b
        mids -= m
    return {"b": sorted(bids), "m": sorted(mids), "g": sorted(top)}


def items(prj, who: dict) -> tuple:
    """(building ids, model ids) of members that are still there."""
    bids = {b.id for b in prj.buildings} & set(who["b"])
    mids = {m.id for m in prj.models} & set(who["m"])
    for g in who["g"]:
        if prj.group(g) is not None:
            b, m = prj.group_items(g)
            bids |= b
            mids |= m
    return bids, mids


def _all(prj) -> list:
    return list((getattr(prj, "panel_data", None) or {}).get("rows") or ())


def row_of(prj, bids, mids) -> dict | None:
    """The newest row one of these buildings and models is in, as a copy or as the first one."""
    bids, mids = set(bids), set(mids)
    for key in ("made", "from"):
        for r in reversed(_all(prj)):
            b, m = items(prj, r[key])
            if b & bids or m & mids:
                return r
    return None


def tidy(prj) -> None:
    """Forget what is no longer there (a new thing can get the number of a deleted one) and rows left without copies."""
    old = _all(prj)
    if not old:
        return
    have = {"b": {b.id for b in prj.buildings}, "m": {m.id for m in prj.models}, "g": {g.id for g in prj.groups}}
    new = []
    for r in old:
        who = {key: {k: [i for i in r[key][k] if i in have[k]] for k in "bmg"} for key in ("from", "made")}
        if not any(who["made"].values()):
            continue
        first = all(who["made"][k][:n] == r["made"][k][:n] for k, n in r["per"].items())
        new.append(r if all(who[key] == r[key] for key in who) else {**r, **who, "at": r["at"] if first else None})
    if new != old:
        from . import panel_data

        panel_data.put(prj, checkpoint=False, rows=new)


# ---------------------------------------------------------------------------------------------- where the copies go
def _foot(prj, bids, mids) -> np.ndarray:
    """The middle of the items seen from above, at their bottom."""
    lo, hi = prj._items_bounds(bids, mids)
    return np.array([(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, lo[2]])


def transforms(prj, bids, mids, kind: str, s: dict) -> list:
    """The moves (4x4) that make the copies of the items."""
    from .project import _rotation_z, _translation

    if kind == "path":
        from .pathtools import points_along

        path = np.array(s["path"], float)
        pos, head = points_along(path, count=s.get("count") if "spacing" not in s else None, spacing=s.get("spacing"),
                                 closed=s["closed"])
        c, out = _foot(prj, bids, mids), []
        for p, h in zip(pos, head):
            a = _translation(*(p - c))
            out.append(_rotation_z(float(h - head[0]), p[:2]) @ a if s["turn"] else a)
        return out
    if kind == "grid":
        return [_translation(c * s["dx"], r * s["dy"]) for r in range(s["rows"]) for c in range(s["cols"]) if r or c]
    step = s["angle"] / (s["count"] if math.isclose(abs(s["angle"]), 360.0) else s["count"] - 1)
    return [_rotation_z(step * i, s["centre"]) for i in range(1, s["count"])]


def record(prj, made: tuple, n: int, bids, mids, kind: str, **settings) -> tuple:
    """Keep how copies were made: *made* (building ids, model ids) of *n* copies, from the items; part of the undo step
    that made them. Returns *made*."""
    from . import panel_data

    s = _settings(kind, settings)
    if s is None or not n or not (made[0] or made[1]):
        return made
    rows = _all(prj)
    new = _row(prj, max((x["id"] for x in rows), default=0) + 1, kind, _members(prj, bids, mids), made, n, s)
    panel_data.put(prj, checkpoint=False, rows=[*rows, new])
    return made


def _row(prj, rid, kind, src, made, n, s) -> dict:
    who = _members(prj, *made)  # the ids come copy by copy
    per = {k: len(v) // n for k, v in who.items()}
    out = {"id": rid, "kind": kind, "from": src, "made": who, "per": per, "at": None, **s}
    return {**out, "at": [float(c) for c in _foot(prj, *_first_copy(prj, out))]}


def _first_copy(prj, r) -> tuple:
    """(building ids, model ids) of the row's first copy."""
    return items(prj, {k: r["made"][k][:r["per"][k]] for k in "bmg"})


def shift_of(prj, r) -> np.ndarray:
    """How far the first copy was moved since the row was made (with everything else, it is taken)."""
    if r["at"] is None:
        return np.zeros(3)
    d = _foot(prj, *_first_copy(prj, r)) - np.asarray(r["at"], float)
    return d if np.linalg.norm(d) > 1e-6 else np.zeros(3)


def count_of(prj, r) -> int:
    """How many copies there are now."""
    return max(math.ceil(len(r["made"][k]) / n) for k, n in r["per"].items() if n)


def settings_of(prj, r) -> dict:
    """The row's settings as they are now: the path (or the circle's centre) where the row stands."""
    s = dict(_settings(r["kind"], r))
    if r["kind"] == "path":
        d = shift_of(prj, r)
        s["path"] = (np.array(s["path"], float) + d).tolist()
    return s


def change(prj, rid: int, **settings) -> tuple:
    """Make the copies of row *rid* again with other settings, in one undo step. Returns their (building ids, model ids).
    What was changed on single copies is lost; what the first one has, they all get."""
    r = next((x for x in _all(prj) if x["id"] == rid), None)
    if r is None:
        raise ValueError("These copies can no longer be changed together.")
    if "spacing" in settings and settings["spacing"] is None:
        settings.pop("spacing")
    base = settings_of(prj, r)
    if "count" in settings and r["kind"] == "path":
        base.pop("spacing", None)
    s = _settings(r["kind"], {**base, **settings})
    if s is None:
        raise ValueError(f"The number has to be between 1 and {MOST:,}, and the spacing above 0.")
    bids, mids = items(prj, r["from"])
    old_b, old_m = items(prj, r["made"])
    if not bids and not mids and r["kind"] == "path" and r["at"] is not None:
        bids, mids = _first_copy(prj, r)  # the first one was deleted: the copy at the start of the path stands in
    if not bids and not mids:
        raise ValueError("What these copies were made from is gone, so they can't be made again.")
    locked_b, locked_m = prj.locked_items()
    if (old_b | bids) & locked_b or (old_m | mids) & locked_m:
        raise ValueError("Some of these copies are locked: unlock them first.")
    moves = transforms(prj, bids, mids, r["kind"], s)
    if len(moves) > MOST:
        raise ValueError(f"That would be {len(moves):,} copies; {MOST:,} is the most.")
    if not moves:
        raise ValueError("That leaves no copies. Delete them instead.")
    old_m = prj._with_attached(old_b, old_m)  # (now: the new copies may come to stand right on the old ones)
    old_holes = door_holes.start(prj, prj.groups_within(old_b, old_m), old_b)
    had = {g.id for g in prj.groups}
    made = prj._copy_with(bids, mids, moves, holes=False)  # checks and takes the undo step
    first = prj._undo[-1]
    stands_in, src = bids <= old_b and mids <= old_m, _members(prj, bids, mids)
    prj.remove_items(old_b, old_m, doors=False)
    if prj._undo and prj._undo[-1] is not first:
        prj._undo.pop()  # one step for both
    door_holes.follow(prj, old_holes)  # the walls close first, then the new windows are set in them
    door_holes.add(prj, [g.id for g in prj.groups if g.id not in had], own=made[0])
    from . import panel_data

    new = _row(prj, rid, r["kind"], src, made, len(moves), s)
    if stands_in:
        new["from"] = {k: new["made"][k][:n] for k, n in new["per"].items()}
    panel_data.put(prj, checkpoint=False, rows=[*(x for x in _all(prj) if x["id"] != rid), new])
    return made
