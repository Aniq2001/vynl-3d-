"""Soften / Smooth of single buildings and models (no Qt; ui/soften_part.py is the panel and the drawing).

A thing with a softening of its own has ``{"angle", "smooth", "coplanar"}``: folds of less than *angle* degrees show no
line; with *smooth* the faces on both sides are shaded as one curved surface; with *coplanar* the lines drawn across a
flat face are not shown either. The shape itself never changes. Buildings keep it in ``panel_data["soft"]``. A model's
angle is in ``project.soft_models`` as before (Soft Edges), and panel_data only has the rest when it is not the usual.
"""
from __future__ import annotations

import math

from . import lines3d, panel_data
from .solid import mark_key

USUAL = {"smooth": True, "coplanar": False}


def of(prj, kind: str, iid: int) -> dict | None:
    """The thing's own softening, None: as the rest of the design. *kind*: "b" a building, "m" a model."""
    e = (panel_data.get(prj, "soft") or {}).get(f"{kind[:1]}{int(iid)}")
    if kind[:1] == "b":
        return e
    angle = prj.soft_models.get(int(iid))
    return None if angle is None else {**USUAL, **(e or {}), "angle": float(angle)}


def can_soften(prj, bids, mids) -> tuple:
    """(building ids, model ids) of these that have faces (free lines have none)."""
    bids, mids = {int(i) for i in bids}, {int(i) for i in mids}
    return (sorted(b.id for b in prj.buildings if b.id in bids),
            sorted(m.id for m in prj.models if m.id in mids and not lines3d.is_lines(m)))


def put(prj, bids, mids, angle: float | None, smooth: bool = True, coplanar: bool = False) -> int:
    """These things get a softening of their own (*angle* None: as the rest of the design again), in one undo step.
    Returns how many changed."""
    if angle is not None and not (math.isfinite(float(angle)) and 0 <= float(angle) <= 180):
        raise ValueError("The angle must be between 0 and 180 degrees.")
    bids, mids = can_soften(prj, bids, mids)
    if not bids and not mids:
        raise ValueError("Select a building or a model first.")
    new = None if angle is None else {"angle": float(angle), "smooth": bool(smooth), "coplanar": bool(coplanar)}
    things = [("b", i) for i in bids] + [("m", i) for i in mids]
    changed = sum(of(prj, k, i) != new for k, i in things)
    if not changed:
        return 0
    prj.checkpoint()
    mine = {f"{k}{i}" for k, i in things}
    soft = {k: v for k, v in (panel_data.get(prj, "soft") or {}).items() if k not in mine}
    models = {k: v for k, v in prj.soft_models.items() if k not in set(mids)}
    if new is not None:
        soft.update({f"b{i}": dict(new) for i in bids})
        models.update({i: new["angle"] for i in mids})
        if {k: new[k] for k in USUAL} != USUAL:
            soft.update({f"m{i}": dict(new) for i in mids})
    prj.soft_models = models
    panel_data.put(prj, checkpoint=False, soft=soft)
    return changed


def flat_marks(solid):
    """*solid* with the lines drawn across its flat faces softened (the Eraser's own marks win)."""
    marks = {mark_key(solid.vertices[a], solid.vertices[b]): "soft" for a, b, _f, _g in solid.coplanar_split_edges()}
    if not marks:
        return solid
    return solid.with_marks({**marks, **(solid.marks or {})})


# ---------------------------------------------------------------------------------------------- inside components
def packed(prj, bids, mids) -> dict:
    """The softening of these things for a component's content: {"b3": {...}, "m7": {...}}."""
    if not prj.soft_models and not panel_data.get(prj, "soft"):
        return {}
    return {f"{k}{i}": dict(e) for k, ids in (("b", bids), ("m", mids)) for i in sorted(ids)
            if (e := of(prj, k, i)) is not None}


def unpacked(prj, rows: dict, bmap: dict, mmap: dict) -> None:
    """A new copy of a component: its things ({id in the content: id here}) look as soft as the content says."""
    if not rows:
        return
    soft, models = dict(panel_data.get(prj, "soft") or {}), dict(prj.soft_models)
    for key, raw in rows.items():
        e = panel_data.soft_entry(raw)
        new = (bmap if key[:1] == "b" else mmap).get(int(key[1:])) if key[1:].isdigit() else None
        if e is None or new is None:
            continue
        if key[0] == "m":
            models[new] = e["angle"]
        if key[0] == "b" or {k: e[k] for k in USUAL} != USUAL:
            soft[f"{key[0]}{new}"] = e
    prj.soft_models = models
    panel_data.put(prj, checkpoint=False, soft=soft)


def forget(prj, bids, mids) -> None:
    mids = set(mids)
    if any(i in mids for i in prj.soft_models):
        prj.soft_models = {k: v for k, v in prj.soft_models.items() if k not in mids}
    panel_data.removed(prj, bids, mids)
