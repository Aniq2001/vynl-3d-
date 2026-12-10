"""Sizes that hang together, and new sizes for a design that is already placed (stairs, a ladder, a tree ...).

Stairs and ladders have sizes that depend on each other: the climb is the number of steps times the riser (the
height of one step), the overall width is the step width plus the stringers (side walls, stiles) on both sides,
and a spiral's tread depth on its walk line follows from its turn. :func:`settle` keeps them consistent after one
of them was typed:

* Climb typed: the riser stays (as near as whole steps allow) and the number of steps follows.
* Riser typed: the climb stays (it is floor to floor), the number of steps follows, and the riser becomes the
  climb shared out over those steps ("3 m climb, 0.18 m riser" gives 17 steps of 176 mm).
* Steps typed: the climb stays and the riser follows.
* Overall width typed: the step width follows; step width or stringers typed: the overall width follows.
* A spiral's step width or overall width (its diameter) typed: its radius follows.
* A spiral's tread depth typed: its turn follows; anything else changed: the turn stays and the tread follows.

:func:`summary` says what the sizes come to (how many steps of how many mm, the pitch, whether the stairs are
comfortable to walk, the footprint). :func:`resize` gives a placed copy new sizes (Entity Info's Sizes): its
component is drawn again at those sizes in the same place, its paint kept part by part, in one undo step."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

COMFORT = (0.55, 0.70)  # m: 2 × riser + tread of stairs that are comfortable to walk (Blondel's rule)
STEEP = 42.0  # degrees: stairs steeper than this are a ship's ladder more than stairs
RESIZABLE = ("ground", "facade")  # models drawn from their sizes; doors and windows are cut into walls instead
STEP_KEYS = ("height", "steps", "riser")
SIDE_KEYS = ("width", "side", "overall")
ROUND_KEYS = ("radius", "width", "overall", "post")
TURN_KEYS = ("turn", "going", "radius", "post", "steps")


def _params(d) -> dict:
    return {p.key: p for p in d.params}


def _clamp(p, x) -> float:
    return min(p.hi, max(p.lo, float(x)))


def linked_keys(d) -> set:
    """The sizes of design *d* that follow one another (typing one can change the others)."""
    keys = set(_params(d))
    out = set()
    if set(ROUND_KEYS) <= keys:
        out |= set(ROUND_KEYS)
    elif set(SIDE_KEYS) <= keys:
        out |= set(SIDE_KEYS)
    if set(STEP_KEYS) <= keys:
        out |= set(STEP_KEYS)
    if set(TURN_KEYS) <= keys:
        out |= set(TURN_KEYS)
    return out


def settle(d, values, changed: str | None = None, given=None) -> dict:
    """Design *d*'s sizes made consistent, after size *changed* was typed (None: the sizes as they come, e.g. from
    a saved component; *given* are the keys that were really there, the rest being defaults). Every size stays
    inside its own range."""
    P = _params(d)
    v = {k: _clamp(p, values.get(k, p.default)) for k, p in P.items()}
    given = set(P) if given is None or changed is not None else set(given)
    keys = set(P)
    if set(ROUND_KEYS) <= keys:
        _round(v, P, changed)
    elif set(SIDE_KEYS) <= keys:
        _sides(v, P, changed)
    if set(STEP_KEYS) <= keys:
        _steps(v, P, changed, given)
    if set(TURN_KEYS) <= keys:
        _turn(v, P, changed)
    return v


def _sides(v, P, changed):
    """Overall width = step width + a stringer (side wall, stile) on each side."""
    if changed == "overall":
        v["width"] = _clamp(P["width"], v["overall"] - 2 * v["side"])
    v["overall"] = _clamp(P["overall"], v["width"] + 2 * v["side"])


def _round(v, P, changed):
    """A spiral: step width = radius - half the centre post; overall width = its diameter."""
    half = v["post"] / 2
    if changed == "width":
        radius = v["width"] + half
    elif changed == "overall":
        radius = v["overall"] / 2
    else:
        radius = v["radius"]
    v["radius"] = _clamp(P["radius"], radius)
    v["width"] = _clamp(P["width"], v["radius"] - half)
    v["overall"] = _clamp(P["overall"], 2 * v["radius"])


def _whole_steps(n: float, climb: float, ps, pr) -> int:
    """*n* steps made whole and kept where the riser (climb / steps) stays inside its own range."""
    n = int(math.floor(float(n) + 0.5))
    lo = max(int(ps.lo), int(math.ceil(climb / pr.hi - 1e-9)))
    hi = min(int(ps.hi), int(math.floor(climb / pr.lo + 1e-9)))
    if lo > hi:
        lo, hi = int(ps.lo), int(ps.hi)
    return min(hi, max(lo, n))


def _steps(v, P, changed, given):
    """Climb = steps × riser."""
    ps, pr, ph = P["steps"], P["riser"], P["height"]
    climb, riser = v["height"], v["riser"]
    if changed in ("height", "riser"):
        n = climb / riser
    elif changed is None and "height" not in given and "steps" in given:
        n = v["steps"]  # sizes saved before the climb was one of them: the climb is steps × riser
        climb = _clamp(ph, round(n) * riser)
    elif changed is None and "steps" not in given:
        n = climb / riser  # (also sizes saved before the steps were one of them: the riser was the aim)
    else:
        n = v["steps"]
    n = _whole_steps(n, climb, ps, pr)
    riser = climb / n
    if not pr.lo - 1e-9 <= riser <= pr.hi + 1e-9:  # (no whole number of steps fits): the climb gives way
        climb = _clamp(ph, n * _clamp(pr, riser))
    v["steps"], v["height"], v["riser"] = float(n), climb, climb / n


def walk_radius(v) -> float:
    """Where a spiral's tread depth is measured: half way across the step."""
    return (v["radius"] + v["post"] / 2) / 2


def _turn(v, P, changed):
    """A spiral: tread depth on the walk line = turn × walk radius / steps."""
    walk = walk_radius(v)
    if changed == "going":
        v["turn"] = _clamp(P["turn"], math.degrees(v["going"] * v["steps"] / walk))
    v["going"] = _clamp(P["going"], math.radians(v["turn"]) * walk / v["steps"])


# =========================================================================== what the sizes come to
def footprint(key: str, values=None) -> tuple:
    """(across, along) metres the design's model takes on the ground, from its mesh."""
    from . import designs as ds

    parts = ds.build(key, values)
    V = np.vstack([p.vertices for p in parts if len(p.vertices)])
    lo, hi = V.min(axis=0), V.max(axis=0)
    return float(hi[0] - lo[0]), float(hi[1] - lo[1])


def _mm(x: float) -> str:
    return f"{x * 1000:.0f} mm"


def summary(key: str, values=None, scale: float = 1.0) -> str:
    """What stairs' or a ladder's sizes come to, drawn *scale* times: "18 steps of 167 mm · pitch 31° · ...". ""
    for designs without steps."""
    from . import designs as ds

    d = ds.design(key)
    v = d.values(values)
    if not set(STEP_KEYS) <= set(_params(d)):
        return ""
    s = float(scale)
    n, riser = int(round(v["steps"])), v["riser"] * s
    across, along = (x * s for x in footprint(key, v))
    if key == "ladder":
        a = v.get("angle", 90.0)
        out = [f"{n} rungs {_mm(riser)} apart", f"{v['overall'] * s:.2f} m wide overall"]
        out.append("upright" if a > 89.5 else f"leans {v['height'] * s / math.tan(math.radians(a)):.2f} m at the "
                                               f"top ({a:g}°)")
        return " · ".join(out)
    out = [f"{n} steps of {_mm(riser)}"]
    going = v["going"] * s if "going" in v else None
    if going is not None:
        if "turn" in v:
            out.append(f"{_mm(going)} tread on the walk line, {v['turn']:g}° turn")
        pitch = math.degrees(math.atan2(riser, going))
        stride = 2 * riser + going
        word = ("comfortable" if COMFORT[0] - 1e-9 <= stride <= COMFORT[1] + 1e-9 else
                "a long stride" if stride > COMFORT[1] else "a short stride")
        out.append(f"pitch {pitch:.0f}°" + (" (steep)" if pitch > STEEP else ""))
        out.append(f"2 × riser + tread {stride:.2f} m: {word}")
    out.append(f"footprint {across:.2f} × {along:.2f} m")
    return " · ".join(out)


# =========================================================================== a placed copy's sizes
@dataclass
class Sized:
    """A placed design copy whose sizes can change (sized_copy)."""

    gid: int
    design: object  # designs.Design
    own: dict  # its component's sizes
    values: dict  # its sizes as drawn: own × scale for the sizes in metres
    scale: float  # the copy's own scale (1: as its sizes say)
    even: bool  # scaled the same every way (a Scale-tool stretch is not: its sizes stay its component's)
    copies: int  # copies of its component in the model


def shown(d, own: dict, scale: float) -> dict:
    """Sizes as drawn *scale* times: the ones in metres scaled."""
    return {p.key: own[p.key] * (scale if p.unit == "m" else 1.0) for p in d.params if p.key in own}


def unshown(d, values: dict, scale: float) -> dict:
    """The component's own sizes for sizes as drawn *scale* times (shown, the other way)."""
    return {p.key: float(values[p.key]) / (scale if p.unit == "m" else 1.0) for p in d.params if p.key in values}


def sized_copy(prj, gid):
    """The placed design copy *gid* as a :class:`Sized`, or None when it isn't one whose sizes can change (a
    group, another component, a door or window cut into a wall, a roof)."""
    from . import designs as ds

    g = prj.group(gid)
    if g is None or not g.is_component:
        return None
    cd = prj.definition(g.definition)
    a = cd.attributes if cd is not None else {}
    d = ds.BY_KEY.get(a.get("design", "")) if a.get("type") == ds.KIND else None
    if d is None or d.place not in RESIZABLE or d.key not in ds.BUILDERS or not d.params:
        return None
    models = cd.content.get("models") or []
    if len(models) != 1 or cd.content.get("buildings") or cd.content.get("groups"):
        return None  # (a design copy is one model; this one was edited into something else)
    own = d.values(ds.values_from(a.get("values", "")))
    axes = np.asarray(g.matrix, float)[:3, :3]
    sizes = np.linalg.norm(axes, axis=0)
    even = bool(np.allclose(sizes, sizes[0], rtol=1e-6))
    scale = float(sizes[0]) if even else 1.0
    return Sized(gid=g.id, design=d, own=own, values=shown(d, own, scale), scale=scale, even=even,
                 copies=len(prj.instances(cd.name)))


def size_text(d, values) -> str:
    """The component's "size" attribute: its main sizes in metres ("1.2m × 3m × 0.28m × 0.167m")."""
    return " × ".join(f"{values[p.key]:g}{p.unit}" for p in d.params if p.unit == "m" and not p.extra)


def resize(prj, gid, values, every: bool = False, scale: float | None = None, own: bool = False):
    """Give the placed design copy *gid* the sizes *values* (as drawn: what Entity Info shows; *own*: the design's
    own sizes, before its Scale, as the Designs panel shows them): its component is drawn again at them, in the
    same place, each part keeping the paint it was given. One undo step. *every*: all copies of its component
    change; else only this copy (it gets a component of its own when there are other copies). *scale*: this copy
    drawn that many times its sizes from now on (as placing at a Scale does; its foot stays where it is), when it
    is scaled evenly. Returns the group (the same one)."""
    from . import design_materials as dm
    from . import designs as ds
    from .groups import content_signature
    from .project import ModelObject

    info = sized_copy(prj, gid)
    if info is None:
        raise ValueError("Only a placed design (stairs, a ladder, pillars, a tree, a balcony ...) can take new "
                         "sizes here.")
    g = prj.group(gid)
    if g.locked or set(prj.group_items(g.id)[1]) & set(prj.locked_items()[1]):
        raise ValueError("It is locked: unlock it first.")
    d = info.design
    given = {k: float(v) for k, v in dict(values).items() if k in info.values}
    mine = {**info.own, **given} if own else unshown(d, {**info.values, **given}, info.scale)
    # one size given: the others follow it as when it is typed in a box; several: they are taken as consistent
    new = settle(d, mine, next(iter(given))) if len(given) == 1 else d.values(mine)
    rescale = scale is not None and info.even and abs(float(scale) - info.scale) > 1e-6
    if ds.values_text(new) == ds.values_text(info.own):
        if not rescale:
            return g
        prj.checkpoint()  # the same sizes, another Scale: only this copy is drawn bigger or smaller
        _rescale(prj, g, float(scale) / info.scale)
        return g
    cd = prj.definition(g.definition)
    old_model = cd.content["models"][0]
    textured = cd.attributes.get("look", "plain") == "textured"
    fresh, before = ds.build(d.key, new), ds.build(d.key, info.own)
    if textured:
        fresh, before = dm.textured(fresh), dm.textured(before)
    parts = keep_paint(old_model.parts, before, fresh)  # paint given to the component (Shift + Paint Bucket)
    model = ModelObject(id=old_model.id, name=old_model.name, parts=parts, matrix=np.asarray(old_model.matrix),
                        layer=old_model.layer, source=old_model.source, color=old_model.color)
    content = dict(cd.content, models=[model])
    size = size_text(d, new)
    old_size = cd.attributes.get("size", "")
    description = (f"{d.tip}. {size}".strip() if cd.description in ("", f"{d.tip}. {old_size}".strip())
                   else cd.description)  # (a description the user wrote stays)
    attributes = dict(cd.attributes, values=ds.values_text(new), size=size)
    copies = prj.instances(cd.name)
    prj.checkpoint()
    if every or len(copies) <= 1:
        nd = replace(cd, description=description, attributes=attributes, content=content)
        prj.definitions = [nd if x is cd else x for x in prj.definitions]
        targets = copies
    else:  # this copy on its own: a component of its own, the others keep theirs
        nd = replace(cd, name=prj.unique_definition_name(cd.name), description=description, attributes=attributes,
                     content=content)
        prj.definitions.append(nd)
        targets = [g]
    nd.signature = content_signature(content)
    painted = {}  # each copy's own paint (a copy painted on its own): {its old parts: its new parts}
    for h in targets:
        if len(h.models) == 1 and prj.model(h.models[0]) is not None:
            painted[h.id] = (list(prj.model(h.models[0]).parts), prj.model(h.models[0]).color)
    made = {_key(old_model.parts): parts}  # copies drawn from the same parts keep sharing them
    if rescale:  # (this copy's own Scale: the others keep theirs)
        g.matrix = _scaled_matrix(g.matrix, float(scale) / info.scale)
    for h in targets:
        h.definition = nd.name
        prj._clear_group(h)
        prj._unpack_into(h, content)
        old = painted.get(h.id)
        if old is None or len(h.models) != 1:
            continue
        k = _key(old[0])
        if k not in made:
            made[k] = keep_paint(old[0], before, fresh)
        m = prj.model(h.models[0])
        m.parts, m.color = list(made[k]), old[1]
        m._bounds_cache = None
    ds._after_added(prj, nd)
    return g


def _scaled_matrix(matrix, k: float) -> np.ndarray:
    """A copy's matrix drawn *k* times bigger round its own origin (the foot it was placed at)."""
    m = np.array(matrix, float)
    m[:3, :3] *= float(k)
    return m


def _rescale(prj, g, k: float):
    """Draw copy *g* *k* times bigger (its sizes and component unchanged), each model keeping its own paint."""
    kept = [(list(m.parts), m.color) for m in (prj.model(i) for i in g.models) if m is not None]
    cd = prj.definition(g.definition)
    g.matrix = _scaled_matrix(g.matrix, k)
    prj._clear_group(g)
    prj._unpack_into(g, cd.content)
    if len(kept) == len(g.models):
        for mid, (parts, colour) in zip(g.models, kept):
            m = prj.model(mid)
            m.parts, m.color = parts, colour
            m._bounds_cache = None


def _key(parts) -> tuple:
    return tuple(id(p) for p in parts)


# =========================================================================== keeping the paint
def _same_look(a, b) -> bool:
    if (a.image is None) != (b.image is None):
        return False
    if a.image is None:
        return tuple(a.color or ()) == tuple(b.color or ())
    return a.image is b.image or (np.shape(a.image) == np.shape(b.image) and np.array_equal(a.image, b.image))


def tile_of(part):
    """(width, height) metres one picture covers on *part* when it is tiled (as the Paint Bucket and real textures
    tile them), or None when it is fitted or mapped another way."""
    from .texturing import box_uv

    V = np.asarray(part.vertices, float)
    F = np.asarray(part.faces, np.int64)
    if part.uv is None or not len(F) or len(part.uv) != len(V):
        return None
    _P, _F, metres = box_uv(V, F, 1.0, 1.0)
    T = np.asarray(part.uv, float)[F].reshape(-1, 2)
    tile = []
    for i in (0, 1):
        ok = np.abs(T[:, i]) > 1e-6
        if not ok.any():
            return None
        ratio = metres[ok, i] / T[ok, i]
        t = float(np.median(ratio))
        if not t > 1e-6 or np.max(np.abs(ratio / t - 1.0)) > 1e-3:
            return None
        tile.append(t)
    return tile[0], tile[1]


def _repainted(part, old):
    """*part* (new shape) with the paint of *old* (its part before the new sizes)."""
    from . import design_materials as dm

    if old.image is None or old.uv is None:
        return dm.painted(part, colour=old.color)
    made = dm.made_here(old.image)
    tile = made[1] if made is not None else tile_of(old)
    if tile is None:
        return dm.painted(part, image=old.image, fit=True)
    return dm.painted(part, image=old.image, tile=tile)


def keep_paint(old_parts, before_parts, new_parts) -> list:
    """*new_parts* with the paint the user gave *old_parts*: a part whose picture or colour is not the one the design
    gives it (*before_parts*: the design at the old sizes, part names alike) takes that paint on its new shape."""
    old = {p.name: p for p in old_parts}
    before = {p.name: p for p in before_parts}
    out = []
    for p in new_parts:
        o, b = old.get(p.name), before.get(p.name)
        if o is None or (b is not None and _same_look(o, b)):
            out.append(p)
        else:
            out.append(_repainted(p, o))
    return out
