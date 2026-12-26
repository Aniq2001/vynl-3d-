"""Small model tools re-made from SketchUp's Tools and Extensions menus (no Qt; ui/extension_tools.py is their mouse
and menus): select everything with the same material or tag, put things on a tag (the Tag tool), flip upside down,
purge what is unused, remove all paint and stretch a footprint to a floor area.

A thing is ("building", id) or ("model", id), as in Project.pick_target. A building's material is its walls' and its
roof's (its own override, else the one for all buildings, else the plain colour); a model's is its paint colour, or
"its own colours" for an unpainted one. Every change is one undo step; things on locked tags are left alone.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np

from . import door_holes, group_tags

ALL = ("building", "model")


def _texture_key(tex) -> tuple:
    if tex.name:
        return ("tex", tex.name)
    return ("tex", hashlib.md5(tex.image.tobytes()).hexdigest())


def _surface_key(prj, bid: int, kind: str, colour_kind) -> tuple:
    tex = prj.building_textures.get(bid, {}).get(kind)
    if tex is None:
        tex = prj.textures.get(kind)
    if tex is not None:
        return _texture_key(tex)
    return ("colour", tuple(prj.colors[colour_kind]))


def material_key(prj, kind: str, iid: int) -> tuple:
    """What a thing is painted with, comparable between things of the same kind."""
    from .outlines import ROOF, WALL

    if kind == "building":
        bid = int(iid)
        ft = getattr(prj, "building_face_textures", {}).get(bid)
        base = ("building", _surface_key(prj, bid, "walls", WALL), _surface_key(prj, bid, "roof", ROOF))
        if ft:
            return base + (tuple(sorted((fk, _texture_key(t)) for fk, t in ft.items())),)
        return base
    m = prj.model(int(iid))
    if m is None:
        raise ValueError("There is no such model.")
    return ("model", ("colour", tuple(m.color)) if m.color is not None else ("own",))


def same_material(prj, kind: str, iid: int) -> tuple[set, set]:
    """(building ids, model ids) painted like the thing."""
    key = material_key(prj, kind, iid)
    if kind == "building":
        return {b.id for b in prj.buildings if material_key(prj, "building", b.id) == key}, set()
    return set(), {m.id for m in prj.models if material_key(prj, "model", m.id) == key}


def tag_of(prj, kind: str, iid: int) -> str:
    thing = prj.building(int(iid)) if kind == "building" else prj.model(int(iid))
    if thing is None:
        raise ValueError(f"There is no such {kind}.")
    return group_tags.tag_of(prj, kind, int(iid))


def same_tag(prj, kind: str, iid: int) -> tuple[set, set]:
    """(building ids, model ids) on the thing's tag."""
    tag = tag_of(prj, kind, iid)
    of_b, of_m = group_tags.shown(prj)
    return {i for i, t in of_b.items() if t == tag}, {i for i, t in of_m.items() if t == tag}


def tag_items(prj, bids, mids, tag: str, context=None) -> int:
    """Put buildings and models on *tag* (one undo step); things on locked tags stay. How many moved. A whole group gets
    the tag itself (group_tags.py; *context*: the group that is open)."""
    locked_b, locked_m = prj.locked_items()
    bids = {int(i) for i in bids} - locked_b
    mids = {int(i) for i in mids} - locked_m
    whole = prj.selected_groups(bids, mids, context) if prj.groups and (bids or mids) else []
    if whole:
        there = {i for g in whole if group_tags.of_group(prj, prj.group(g)) == tag for i in prj.group_items(g)[0]}, \
            {i for g in whole if group_tags.of_group(prj, prj.group(g)) == tag for i in prj.group_items(g)[1]}
        bids, mids = bids - there[0], mids - there[1]
        return group_tags.put(prj, bids, mids, tag, context) if bids or mids else 0
    bids = {b.id for b in prj.buildings if b.id in bids and b.layer != tag}
    mids = {m.id for m in prj.models if m.id in mids and m.layer != tag}
    if not bids and not mids:
        return 0
    prj.move_to_layer(bids, mids, tag)
    return len(bids) + len(mids)


# ---------------------------------------------------------------------------------------------- flip upside down
def _z_reflection(zc: float) -> np.ndarray:
    a = np.eye(4)
    a[2, 2], a[2, 3] = -1.0, 2.0 * zc
    return a


def flip_z(prj, bids, mids) -> int:
    """Flip Along the blue direction: models and shaped buildings turn upside down about the selection's middle
    height (one undo step). A plain block looks the same flipped, so it stays as it is. How many were flipped."""
    from . import roof_alone, roofs
    from .project import _transform_building, _with_solid

    locked_b, locked_m = prj.locked_items()
    blds = [b for b in prj.buildings if b.id in {int(i) for i in bids} and b.id not in locked_b]
    mdls = [m for m in prj.models if m.id in {int(i) for i in mids} and m.id not in locked_m]
    lows, highs = [], []
    for b in blds:
        lo, hi = roofs.whole(b).bounds
        lows.append(float(lo[2]))
        highs.append(max(float(hi[2]), float(b.top_z if b.top_z is not None else b.roof_z)))
    for m in mdls:
        lo, hi = m.bounds()
        lows.append(float(lo[2]))
        highs.append(float(hi[2]))
    shaped = [b for b in blds if b.solid is not None or b.roof is not None]
    if not shaped and not mdls:
        return 0
    along = prj._with_attached([b.id for b in shaped], [m.id for m in mdls]) - locked_m  # their doors and windows too
    from .solid_ops import _unique_for

    a = _z_reflection((min(lows) + max(highs)) / 2.0)
    prj.checkpoint()
    _unique_for(prj, [b.id for b in shaped], [m.id for m in mdls])  # a component copy: the others stay
    if along:
        base = prj.item_pose([], along, holes=False)
        base["holes"] = door_holes.start(prj, set(base["groups"]), [b.id for b in shaped])  # (these turn too, below)
        prj._apply_transform(base, a)
    for b in shaped:
        i = next(k for k, x in enumerate(prj.buildings) if x.id == b.id)
        nb = _transform_building(b, a) if b.solid is None else _with_solid(b, b.solid.transformed(a))
        prj.buildings[i] = nb if b.roof is None else prj._with_roof(nb, roof_alone.transformed(b.roof, a))
    if shaped and prj.building_mesh is not None:
        prj._rebuild()
    elif shaped:
        prj._refresh_stickers()
    return len(shaped) + len(mdls)


# ---------------------------------------------------------------------------------------------- purge, remove paint
def purge_unused(prj) -> dict:
    """Remove the components with no copy in the model and the tags with nothing on them (never tag "0" or the
    current tag), in one undo step. {"components": names, "tags": names} of what went."""
    used_defs = prj.used_definitions()
    gone_defs = [d.name for d in prj.definitions if d.name not in used_defs]
    used_tags = {b.layer for b in prj.buildings} | {m.layer for m in prj.models} | {"0", prj.current_layer}
    used_tags |= group_tags.used(prj)
    gone_tags = [lay.name for lay in prj.layers if lay.name not in used_tags]
    if gone_defs or gone_tags:
        prj.checkpoint()
        prj.definitions = [d for d in prj.definitions if d.name not in gone_defs]
        prj.layers = [lay for lay in prj.layers if lay.name not in gone_tags]
    return {"components": gone_defs, "tags": gone_tags}


def remove_all_paint(prj) -> int:
    """Buildings back to the materials for all buildings, models back to their own colours (one undo step). How
    many things changed."""
    painted_b = {bid for bid, d in prj.building_textures.items() if d}
    painted_b |= {bid for bid, d in getattr(prj, "building_face_textures", {}).items() if d}
    painted_m = [m for m in prj.models if m.color is not None]
    if not painted_b and not painted_m:
        return 0
    prj.checkpoint()
    prj.building_textures = {}
    if hasattr(prj, "building_face_textures"):
        prj.building_face_textures = {}
    for m in painted_m:
        m.color = None
    return len(painted_b) + len(painted_m)


# ---------------------------------------------------------------------------------------------- stretch to area
def stretch_to_area(prj, bid: int, area: float, axis: str | None = None):
    """Scale building *bid*'s footprint about its middle so its floor area is *area* m²: evenly, or along "x"
    (red) or "y" (green) only. One undo step; its stickers go with it. Returns the new building."""
    b = prj.building(int(bid))
    if b is None:
        raise ValueError("There is no such building.")
    area = float(area)
    if not math.isfinite(area) or area <= 0:
        raise ValueError("Type a floor area above 0, like 120.")
    if b.id in prj.locked_items()[0]:
        raise ValueError("That building is locked (its tag or its group): unlock it first.")
    old = float(b.polygon.area)
    if old <= 0:
        raise ValueError("That building has no floor area to stretch.")
    k = area / old
    if axis is None:
        fx = fy = math.sqrt(k)
    elif str(axis).lower() == "x":
        fx, fy = k, 1.0
    elif str(axis).lower() == "y":
        fx, fy = 1.0, k
    else:
        raise ValueError('Stretch along "x" or "y", or leave it out for both.')
    cx, cy = b.polygon.centroid.coords[0]
    a = np.eye(4)
    a[0, 0], a[1, 1] = fx, fy
    a[0, 3], a[1, 3] = cx * (1.0 - fx), cy * (1.0 - fy)
    from .solid_ops import _unique_for

    prj.checkpoint()
    _unique_for(prj, [b.id])  # a component copy: the other copies stay as they are
    prj._transform_items([b.id], [], lambda _base: a, checkpoint=False, base=None)
    return prj.building(b.id)
