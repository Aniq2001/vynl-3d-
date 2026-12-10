"""Small model tools re-made from SketchUp's Tools and Extensions menus (no Qt; ui/extension_tools.py is their mouse
and menus): select everything with the same material or tag, put things on a tag (the Tag tool), flip upside down,
purge what is unused, remove all paint and stretch a footprint to a floor area.

A thing is ("building", id) or ("model", id), as in Project.pick_target. A building's material is its walls' and its
roof's (its own override, else the one for all buildings, else the plain colour); a model's is its paint colour, or
"its own colours" for an unpainted one. Every change is one undo step; things on locked tags are left alone.
"""
from __future__ import annotations

import hashlib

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
        return ("building", _surface_key(prj, bid, "walls", WALL), _surface_key(prj, bid, "roof", ROOF))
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
    return thing.layer


def same_tag(prj, kind: str, iid: int) -> tuple[set, set]:
    """(building ids, model ids) on the thing's tag."""
    tag = tag_of(prj, kind, iid)
    return {b.id for b in prj.buildings if b.layer == tag}, {m.id for m in prj.models if m.layer == tag}


def tag_items(prj, bids, mids, tag: str) -> int:
    """Put buildings and models on *tag* (one undo step); things on locked tags stay. How many moved."""
    locked_b, locked_m = prj.locked_items()
    bids = {int(i) for i in bids} - locked_b
    mids = {int(i) for i in mids} - locked_m
    bids = {b.id for b in prj.buildings if b.id in bids and b.layer != tag}
    mids = {m.id for m in prj.models if m.id in mids and m.layer != tag}
    if not bids and not mids:
        return 0
    prj.move_to_layer(bids, mids, tag)
    return len(bids) + len(mids)
