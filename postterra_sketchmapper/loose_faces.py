"""Explode a building, as SketchUp does with a group: its walls and its roof piece become one shape whose faces and
edges are loose (no Qt; picking them one by one is ui/face_select.py, the Eraser ui/erase_edges.py).

Nothing moves and nothing looks different. The faces still hang together, so Push/Pull and Move work as before; what
changes is that a click takes one face or edge, and Delete and the Eraser take just that. ``Building.exploded`` says
so; :func:`whole_again` (Make Whole) or a group round it makes it one thing to click again."""
from __future__ import annotations

from dataclasses import replace

from .face_pick import inside_point


def can_explode(b) -> bool:
    """Not apart yet, or with a roof piece put on since."""
    return b is not None and (not b.exploded or b.roof is not None)


def _needed(prj, bid: int):
    b = prj.building(int(bid))
    if b is None:
        raise ValueError("That building is not in the design any more.")
    if b.id in prj.locked_items()[0]:
        raise ValueError(f"'{b.name or f'Building #{b.id}'}' is locked (its tag or its group): unlock it first.")
    return b


def _looks(prj, b0, nb) -> dict:
    """{face key: texture} for the faces of *nb* so that each looks as that place did on *b0*."""
    from .editable import _plain
    from .outlines import solid_kinds
    from .project import KIND_NAMES

    own = prj.building_face_textures.get(b0.id, {})
    over = prj.building_textures.get(b0.id, {})
    colours = {name: prj.colors[k] for k, name in KIND_NAMES.items()}
    out = {}
    for f, k in enumerate(solid_kinds(nb.solid)):
        p, n = inside_point(nb.solid, f), nb.solid.normal(f)
        on_roof = b0.roof is not None and b0.roof.solid.face_at(p, n, tol=0.01) is not None
        key = prj._face_key_for_building(b0, p, n, roof_part=on_roof)
        if key in own:
            out[f"solid:{f}"] = own[key]
            continue
        was, now = prj._face_key_kind(b0, key), KIND_NAMES[int(k)]
        if key is None or was == now:
            continue
        look, plain = (over.get(x) or prj.textures.get(x) for x in (was, now))
        if look is not plain or (look is None and colours[was] != colours[now]):
            out[f"solid:{f}"] = look or _plain(colours[was])
    return out


def explode(prj, bids) -> list:
    """The buildings *bids* taken apart into loose faces and edges (one undo step; all of them or, with a ValueError,
    none). Returns them; they keep their numbers."""
    from .project import _with_solid
    from .roofs import whole

    made = {}
    for b0 in [_needed(prj, i) for i in bids]:
        if not can_explode(b0):
            raise ValueError("It is exploded already: click one face or edge of it.")
        nb = replace(_with_solid(replace(b0, roof=None), whole(b0)), exploded=True)
        made[b0.id] = nb, _looks(prj, b0, nb)
    if not made:
        return []
    prj.checkpoint()
    prj.buildings = [made[b.id][0] if b.id in made else b for b in prj.buildings]
    for i, (_nb, looks) in made.items():
        prj.building_face_textures.pop(i, None)
        if looks:
            prj.building_face_textures[i] = looks
    prj._rebuild()
    return [prj.building(i) for i in made]


def whole_again(prj, bids) -> list:
    """The exploded buildings *bids* are one thing each to click again (one undo step); they keep their shape."""
    ids = {_needed(prj, i).id for i in bids}
    if not all(prj.building(i).exploded for i in ids):
        raise ValueError("It is one piece already.")
    if ids:
        prj.checkpoint()
        prj.buildings = [replace(b, exploded=False) if b.id in ids else b for b in prj.buildings]
    return [prj.building(i) for i in sorted(ids)]
