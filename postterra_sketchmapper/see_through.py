"""How see-through a surface is, in per cent, and ready kinds of glass. No Qt here.

The opacity is kept in the surface's finish (``project.pbr_overrides``), so it is saved and undone with the rest. A
finish that only says how see-through a surface is leaves its light and colour as they are (:func:`only_opacity`).
Glass also has a colour: buildings get a plain picture of it, models their paint colour.

:func:`with_opacity` gives the surfaces their finish's opacity for the files that know only ``SceneObject.opacity``
(GLB, glTF, OBJ, DAE, SKP, KMZ, SLPK ...); export_nodes.py (IFC, FBX, web page) reads the finish itself.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from . import pbr_materials as pbr

SURFACES = ("walls", "roof", "all")
LEAST = int(round(100 * pbr.OPACITY_RANGE[0]))  # so that it can still be seen, and clicked
GLASS = {  # name -> (colour, per cent, roughness)
    "Clear glass": ((214, 232, 236), 25, 0.06),
    "Green glass": ((148, 196, 178), 40, 0.08),
    "Blue glass": ((120, 164, 200), 45, 0.08),
    "Grey glass": ((120, 126, 132), 50, 0.10),
    "Smoked glass": ((62, 60, 58), 68, 0.12),
    "Frosted glass": ((232, 238, 240), 65, 0.55),
}


class SeeThroughError(ValueError):
    """It cannot be done; the text says why."""


def percent(value) -> int:
    """40, "40" or "40%" as a whole per cent, 5 to 100."""
    try:
        v = float(str(value).strip().rstrip("%").strip())
    except ValueError:
        raise SeeThroughError(f"“{value}” is not a number. Type a per cent from {LEAST} to 100.") from None
    if not np.isfinite(v) or not 0 <= v <= 100:
        raise SeeThroughError(f"Type a per cent from {LEAST} (almost invisible) to 100 (solid).")
    return max(LEAST, int(round(v)))


def find_glass(name) -> str:
    low = " ".join(str(name).split()).lower()
    for known in GLASS:
        if low and (known.lower() == low or known.lower().split()[0] == low):
            return known
    raise SeeThroughError(f"There is no glass called “{name}”. There are: {', '.join(GLASS)}.")


def keys_for(project, buildings=(), models=(), surface: str = "walls") -> list[str]:
    """The finishes to change for what is selected; nothing selected: that surface of all buildings."""
    if surface not in SURFACES:
        raise SeeThroughError("Choose walls, roof or all.")
    kinds = ("walls", "roof", "floor") if surface == "all" else (surface,)
    keys = [pbr.pbr_key_model(m) for m in sorted(models)]
    keys += [pbr.pbr_key_building(b, kind=k) for b in sorted(buildings) for k in kinds]
    if not keys:
        if not project.buildings:
            raise SeeThroughError("Select a model first, or draw a building.")
        keys = [pbr.pbr_key_surface(k) for k in kinds]
    return keys


def face_keys(project, bid: int, face_key: str) -> list[str]:
    """One face of a building (with the gable end that runs on from a wall, as painting does)."""
    return [pbr.pbr_key_building(bid, face_key=k) for k in project.merged_face_keys(bid, face_key)]


def _parts(key: str) -> tuple:
    """("surface", kind) / ("model", id) / ("building", id, kind or None, face key or None)."""
    p = key.split(":", 3)
    if p[0] == "surface":
        return "surface", p[1]
    if p[0] == "model":
        return "model", int(p[1])
    face = p[3] if len(p) == 4 and p[2] == "face" else None
    return "building", int(p[1]), (p[2] if len(p) == 3 else None), face


def _finish(project, key) -> pbr.PBRProperties:
    """The finish a surface has now: its own, or the one it takes from its building or from all buildings."""
    if key in project.pbr_overrides:
        return project.get_pbr(key)
    what = _parts(key)
    if what[0] == "building":
        _b, bid, kind, face = what
        if face is not None:
            kind = project._face_key_kind(bid, face)
        return project.resolve_pbr(building_id=bid, kind=kind, face_key=face) or pbr.PBRProperties()
    return pbr.PBRProperties()


def opacity_of(project, key) -> int:
    return int(round(100 * _finish(project, key).opacity))


def set_opacity(project, keys, value) -> int:
    """Make the surfaces *value* per cent solid (100: solid), as one undo step. Their other finish stays."""
    see = percent(value)
    new = {}
    for key in keys:
        finish = _finish(project, key)
        finish.opacity = see / 100.0
        if finish.preset in pbr.PBR_PRESETS:
            finish.preset = ""
        new[key] = finish
    _keep(project, new)
    return see


def _keep(project, new: dict) -> None:
    project.checkpoint()
    out = dict(project.pbr_overrides)
    for key, finish in new.items():
        plain = finish.is_default() and (key.startswith(("surface:", "model:"))
                                         or not _has_wider(out, key))
        if plain:
            out.pop(key, None)
        else:
            out[key] = finish.to_dict()
    project.pbr_overrides = out


def _has_wider(overrides, key) -> bool:
    """Does a wider finish reach this building surface? Then a solid one must say so itself."""
    bid = key.split(":")[1]
    return any(k.startswith("surface:") or k == f"building:{bid}" or k.startswith(f"building:{bid}:")
               for k in overrides if k != key)


def set_glass(project, keys, name) -> str:
    """Make the surfaces glass of a ready kind, colour and all, as one undo step."""
    from .project import SurfaceTexture

    name = find_glass(name)
    rgb, see, rough = GLASS[name]
    _keep(project, {k: pbr.PBRProperties(roughness=rough, metallic=0.0, specular=0.8, opacity=see / 100.0, preset=name)
                    for k in keys})
    pane = SurfaceTexture(np.full((4, 4, 3), rgb, np.uint8), 1.0, 1.0, name)
    models = set()
    for key in keys:
        what = _parts(key)
        if what[0] == "model":
            models.add(what[1])
        elif what[0] == "surface":
            project.textures = {**project.textures, what[1]: pane}
            project.building_textures = {b: {k: t for k, t in d.items() if k != what[1]}
                                         for b, d in project.building_textures.items()}
        else:
            _b, bid, kind, face = what
            table = "building_face_textures" if face is not None else "building_textures"
            all_ = getattr(project, table)
            setattr(project, table, {**all_, bid: {**all_.get(bid, {}), (face or kind): pane}})
    if models:
        project.models = [replace(m, color=tuple(rgb)) if m.id in models else m for m in project.models]
    return name


def only_opacity(finish) -> bool:
    """Whether a finish says nothing but how see-through the surface is."""
    if finish is None or finish.opacity >= 1.0:
        return False
    rest = finish.copy()
    rest.opacity = 1.0
    return rest.is_default()


def is_glass(finish) -> bool:
    """Whether a finish is one of the ready glasses as it was put on (not changed since)."""
    ready = GLASS.get(getattr(finish, "preset", None))
    return ready is not None and abs(finish.roughness - ready[2]) < 1e-6 and not finish.metallic


def any_see_through(objects) -> bool:
    return any(getattr(o.pbr, "opacity", 1.0) < 1.0 or o.opacity < 1.0 for o in objects)


def with_opacity(objects) -> list:
    """The surfaces for a file, with the opacity of their finish in ``SceneObject.opacity``."""
    for o in objects:
        see = getattr(getattr(o, "pbr", None), "opacity", 1.0)
        if see < 1.0:
            o.opacity = float(o.opacity) * float(see)
            o.pbr = None  # (counted once)
    return objects
