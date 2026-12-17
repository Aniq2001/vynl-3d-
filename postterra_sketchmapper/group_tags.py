"""A group or a component copy has a tag of its own (``Group.tag``, "" is Untagged), beside the tags of the things in
it: it hides and locks everything inside, and what is Untagged inside a tagged group is exported with the group's tag
(no Qt). project.py asks ``flagged`` for what is hidden or locked."""
from __future__ import annotations

from dataclasses import replace

NONE = "0"


def flagged(prj, names) -> tuple:
    """(building ids, model ids) inside groups on one of the tags *names*."""
    bids, mids = set(), set()
    for g in prj.groups:
        if g.tag and g.tag in names:
            b, m = prj.group_items(g.id)
            bids |= b
            mids |= m
    return bids, mids


def shown(prj) -> tuple:
    """({building id: tag}, {model id: tag}): its own tag, or for an Untagged thing that of the innermost tagged group."""
    of_b = {b.id: str(b.layer) for b in prj.buildings}
    of_m = {m.id: str(m.layer) for m in prj.models}
    if any(g.tag for g in prj.groups):
        by_id = {g.id: g for g in prj.groups}
        for g in prj.groups:
            x, seen = g, 0
            while x is not None and not x.tag and seen < 64:
                x, seen = by_id.get(x.parent), seen + 1
            if x is None or not x.tag:
                continue
            for ids, out in ((g.buildings, of_b), (g.models, of_m)):
                for i in ids:
                    if out.get(i) == NONE:
                        out[i] = x.tag
    return of_b, of_m


def tag_of(prj, kind: str, iid) -> str:
    """The tag a building or model ("building" / "model", or "b" / "m") shows with."""
    thing = prj.building(iid) if kind[:1] == "b" else prj.model(iid)
    if thing is None:
        return NONE
    if str(thing.layer) != NONE or not any(g.tag for g in prj.groups):
        return str(thing.layer)
    gid = prj.owner_of("building" if kind[:1] == "b" else "model", iid)
    for g in (prj.group(i) for i in (prj.group_chain(gid) if gid is not None else ())):  # the innermost first
        if g is not None and g.tag:
            return g.tag
    return NONE


def on_tag(prj, name) -> tuple:
    """(building ids, model ids) on the tag *name*, with everything in the groups that are on it."""
    b, m = flagged(prj, {name}) if name != NONE else (set(), set())
    return (b | {x.id for x in prj.buildings if x.layer == name}, m | {x.id for x in prj.models if x.layer == name})


def used(prj) -> set:
    return {g.tag for g in prj.groups if g.tag}


def of_group(prj, g) -> str:
    """What the Tag box of a group shows: its tag, or in designs of before the one tag all its things were put on."""
    return g.tag or _of_all(prj, g) or NONE


def _of_all(prj, g):
    """The tag (not Untagged) all things in the group were put on one by one; None for tags they got in a component."""
    bids, mids = prj.group_items(g.id)
    tags = {b.layer for b in prj.buildings if b.id in bids} | {m.layer for m in prj.models if m.id in mids}
    if len(tags) != 1 or tags == {NONE}:
        return None
    tag = tags.pop()
    d = prj.definition(g.definition) if g.definition else None
    own = {x.layer for k in ("buildings", "models") for x in d.content.get(k, [])} if d is not None else set()
    return None if tag in own else tag


def put(prj, bids, mids, tag: str, context=None) -> int:
    """Put the selection on *tag* in one undo step: a whole group (seen from the open group *context*) gets the tag
    itself and the things in it keep theirs; the others move as before. How many things it was."""
    lay = prj._need_layer(tag)
    bids, mids = prj._selection(bids, mids)
    whole = [prj.group(getattr(g, "id", g)) for g in prj.selected_groups(bids, mids, context)] if prj.groups else []
    loose_b, loose_m = set(bids), set(mids)
    move_b, move_m = set(), set()
    for g in whole:
        b, m = prj.group_items(g.id)
        loose_b -= b
        loose_m -= m
        if not g.tag and _of_all(prj, g) is not None:  # the old way: each thing in it had the tag
            move_b |= b
            move_m |= m
    prj.checkpoint()
    prj.buildings = [replace(b, layer=lay.name if b.id in loose_b else NONE) if b.id in loose_b | move_b else b
                     for b in prj.buildings]
    for m in prj.models:
        if m.id in loose_m | move_m:
            m.layer = lay.name if m.id in loose_m else NONE
    ids = {g.id for g in whole}
    for g in prj.groups:
        if g.id in ids:
            g.tag = "" if lay.name == NONE else lay.name
    return len(bids) + len(mids)


def relayer(prj, old: str, new: str) -> None:
    """A tag was renamed or deleted: the groups on it and what is kept in the components follow."""
    from .groups import content_signature

    for g in prj.groups:
        if g.tag == old:
            g.tag = "" if new == NONE else new
    out = []
    for d in prj.definitions:
        c = d.content or {}
        if old in names_in(c):
            c = renamed(c, {old: new})
            d = replace(d, content=c, signature=content_signature(c))
        out.append(d)
    prj.definitions = out


def names_in(content) -> set:
    """The tags used in the content of a component."""
    return ({x.layer for k in ("buildings", "models") for x in content.get(k, [])}
            | {r["tag"] for r in content.get("groups", []) if r.get("tag")})


def renamed(content, names: dict) -> dict:
    """The content of a component with its tags called otherwise."""
    out = dict(content)
    for k in ("buildings", "models"):
        if k in content:
            out[k] = [replace(x, layer=names[x.layer]) if x.layer in names else x for x in content[k]]
    if "groups" in content:
        out["groups"] = [groups_record(r, names) for r in content["groups"]]
    return out


def groups_record(r: dict, names: dict) -> dict:
    """One group kept in a component, with its tag called otherwise."""
    if r.get("tag") not in names:
        return r
    r = dict(r, tag=names[r["tag"]])
    if r["tag"] == NONE:
        del r["tag"]
    return r


def hand_down(prj, g) -> None:
    """Before a group is taken apart: what is Untagged in it gets its tag, so hidden things stay hidden."""
    if not g.tag:
        return
    ids = set(g.buildings)
    prj.buildings = [replace(b, layer=g.tag) if b.id in ids and b.layer == NONE else b for b in prj.buildings]
    for m in prj.models:
        if m.id in g.models and m.layer == NONE:
            m.layer = g.tag
    for c in prj.children(g.id):
        if not c.tag:
            c.tag = g.tag


def as_shown(prj) -> tuple:
    """(buildings, models) for a writer that only knows their own tags: copies where a group's tag counts."""
    of_b, of_m = shown(prj)
    return ([b if of_b[b.id] == b.layer else replace(b, layer=of_b[b.id]) for b in prj.buildings],
            [m if of_m[m.id] == m.layer else replace(m, layer=of_m[m.id]) for m in prj.models])
