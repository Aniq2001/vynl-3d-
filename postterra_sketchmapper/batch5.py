"""Cutting with a box or a plane, taking a thing apart into its loose pieces, 3D Text that can be changed later,
templates, and which way is north. The parts without a window; ui/section_box_part.py and ui/batch5_part.py use them."""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

from . import panel_data, solid_ops

MIN_SIDE = 0.01  # m: a section box is never thinner than this (IngeTrazo: 1 cm)
MAX_PIECES = 500
VTK_PLANES = 6  # a picture is cut by at most this many planes


# ---------------------------------------------------------------------------------------------- the section box
def clean_box(raw) -> dict | None:
    """{"lo", "hi", "on"} from a file, or None when it is no box."""
    try:
        lo, hi = ([float(v) for v in raw[k]] for k in ("lo", "hi"))
    except (TypeError, KeyError, ValueError, OverflowError):
        return None
    if len(lo) != 3 or len(hi) != 3 or not all(map(math.isfinite, lo + hi)):
        return None
    if any(b - a < MIN_SIDE * 0.5 for a, b in zip(lo, hi)):
        return None
    return {"lo": lo, "hi": hi, "on": raw.get("on", True) is not False}


def box_round(lo, hi, margin: float = 0.02) -> dict:
    """A box a little bigger than lo..hi."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    m = max(0.05, margin * float((hi - lo).max()))
    return {"lo": [float(v) for v in lo - m], "hi": [float(v) for v in hi + m], "on": True}


def face_centre(box, face: int) -> np.ndarray:
    """The middle of face 0..5 (low x, high x, low y, high y, low z, high z)."""
    lo, hi = np.asarray(box["lo"], float), np.asarray(box["hi"], float)
    c = (lo + hi) / 2.0
    c[face // 2] = hi[face // 2] if face % 2 else lo[face // 2]
    return c


def face_out(face: int) -> np.ndarray:
    d = np.zeros(3)
    d[face // 2] = 1.0 if face % 2 else -1.0
    return d


def move_face(box, face: int, out: float) -> dict:
    """The box with one face moved *out* metres (less than 0: into the model); it never turns inside out."""
    lo, hi, i = list(box["lo"]), list(box["hi"]), face // 2
    if face % 2:
        hi[i] = max(hi[i] + float(out), lo[i] + MIN_SIDE)
    else:
        lo[i] = min(lo[i] - float(out), hi[i] - MIN_SIDE)
    return {**box, "lo": lo, "hi": hi}


def box_planes(box, lo=None, hi=None, room: int = VTK_PLANES) -> list[dict]:
    """The faces that cut something as section planes ({"id", "origin", "normal"}, normal into the box). lo..hi are the
    model's bounds: a face outside them cuts nothing. At most *room* of them, the deepest cuts first."""
    out = []
    for f in range(6):
        c, i = face_centre(box, f), f // 2
        depth = math.inf
        if lo is not None:
            depth = float(hi[i]) - c[i] if f % 2 else c[i] - float(lo[i])
            if depth <= 1e-9:
                continue
        out.append((depth, {"id": -1 - f, "origin": [float(v) for v in c], "normal": [float(v) for v in -face_out(f)]}))
    out.sort(key=lambda d: -d[0])
    return [p for _d, p in out[:max(room, 0)]]


def box_edges(box) -> list[np.ndarray]:
    """The 12 edges as lines."""
    lo, hi = np.asarray(box["lo"], float), np.asarray(box["hi"], float)
    bottom = np.array([[lo[0], lo[1], lo[2]], [hi[0], lo[1], lo[2]], [hi[0], hi[1], lo[2]], [lo[0], hi[1], lo[2]]])
    top = bottom + [0, 0, hi[2] - lo[2]]
    return [np.vstack([bottom, bottom[:1]]), np.vstack([top, top[:1]])] + [
        np.array([a, b]) for a, b in zip(bottom, top)]


# ---------------------------------------------------------------------------------------------- cut in two, take apart
def _plane_axes(normal) -> tuple:
    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    a = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(a, n)
    u /= np.linalg.norm(u)
    return u, np.cross(n, u), n


def half_space(V, origin, normal) -> tuple:
    """A closed box that holds everything of *V* on the side *normal* points to."""
    u, v, n = _plane_axes(normal)
    V = np.asarray(V, float)
    c = np.asarray(origin, float)
    c = c + (V.mean(axis=0) - c) - n * float(np.dot(V.mean(axis=0) - c, n))  # in the plane, by the thing's middle
    size = 2.0 * float(np.linalg.norm(V - V.mean(axis=0), axis=1).max()) + 1.0
    ring = [c + size * (a * u + b * v) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    P = np.array(ring + [p + n * 2.0 * size for p in ring])
    F = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7]]
    for i in range(4):
        j = (i + 1) % 4
        F += [[i, j, j + 4], [i, j + 4, i + 4]]
    return P, np.array(F, np.int64)


def crosses(prj, kind: str, iid: int, origin, normal) -> bool:
    """The plane goes through the thing, with something on both sides."""
    thing = prj.building(iid) if kind == "b" else prj.model(iid)
    if thing is None:
        return False
    V = solid_ops.mesh_of_building(thing)[0] if kind == "b" else thing.world_mesh()[0]
    if not len(V):
        return False
    d = (np.asarray(V, float) - np.asarray(origin, float)) @ (np.asarray(normal, float) / np.linalg.norm(normal))
    return bool(d.min() < -1e-4 and d.max() > 1e-4)


def split_by_plane(prj, bids, mids, origin, normal) -> dict:
    """Cut each building and model the plane goes through in two closed things (one undo step). The side the normal
    points away from keeps the number and the name. {"buildings", "models"}: every piece. ValueError: nothing to cut."""
    todo = [(k, int(i)) for k, ids in (("b", bids), ("m", mids)) for i in sorted(ids)
            if crosses(prj, k, int(i), origin, normal)]
    if not todo:
        raise ValueError("The cut doesn't go through what is selected.")
    plans = []
    for kind, iid in todo:
        it = solid_ops._resolve(prj, (kind, iid))  # says it when a model isn't closed
        solid_ops._check_free(prj, [it])
        V, F = half_space(it.mesh[0], origin, normal)
        knife = (V, F, None, np.zeros(len(F), np.int64))
        cut = [(tuple(it.palette[0][0]), None, "Cut")]
        near = solid_ops._joined(it.mesh, it.palette, knife, cut, "subtract")
        far = solid_ops._joined(it.mesh, it.palette, knife, cut, "intersect")
        if solid_ops._empty(near[0]) or solid_ops._empty(far[0]):
            continue
        plans.append((it, near, far))
    if not plans:
        raise ValueError("The cut doesn't go through what is selected.")
    out = {"buildings": [], "models": []}
    with solid_ops._OneStep(prj):
        for it, near, far in plans:
            solid_ops._unique_for(prj, it.bids, it.mids)
            extra = []
            parts = solid_ops._split_mesh(far[0]) if it.kind == "b" else [far[0]]  # a U cut across: two buildings
            others = [solid_ops._place(prj, p, far[1], it, it.kind == "b", new=True) for p in parts]
            first = solid_ops._place(prj, *near, it, it.kind == "b", extra=extra)
            if first[0] == "m" and it.kind == "b":  # it can't stand as a building any more
                solid_ops._remove(prj, [it], set(), None, result=(first, near[0]))
            for kind, iid in (first, *others, *extra):
                out["buildings" if kind == "b" else "models"].append(iid)
    return out


def split_into_pieces(prj, bids, mids) -> dict:
    """Every loose part of the selected buildings and models becomes a thing of its own (one undo step)."""
    plans = []
    for kind, iid in [("b", int(i)) for i in sorted(bids)] + [("m", int(i)) for i in sorted(mids)]:
        if kind == "b":
            b = prj.building(iid)
            if b is None:
                continue
            it = solid_ops._Item("b", iid, f"Building #{iid}", {iid}, set(), solid_ops.mesh_of_building(b),
                                 solid_ops._building_palette(prj), b.layer, b.name)
        else:
            m = prj.model(iid)
            if m is None:
                continue
            it = solid_ops._Item("m", iid, f"'{m.name}'", set(), {iid}, solid_ops.mesh_of_model(m),
                                 solid_ops._model_palette(m), m.layer, m.name)
        pieces = solid_ops._split_mesh(it.mesh)
        if len(pieces) > 1:
            plans.append((it, pieces))
    if not plans:
        raise ValueError("What is selected is all in one piece.")
    if sum(len(p) for _i, p in plans) > MAX_PIECES:
        raise ValueError(f"That would make more than {MAX_PIECES} things: select less of it.")
    out = {"buildings": [], "models": []}
    solid_ops._check_free(prj, [it for it, _p in plans])
    with solid_ops._OneStep(prj):
        for it, pieces in plans:
            solid_ops._unique_for(prj, it.bids, it.mids)
            if it.kind == "b":
                extra = []
                first = solid_ops._place(prj, it.mesh, it.palette, it, True, extra=extra)
                done = [first, *extra]
                if first[0] == "m":
                    solid_ops._remove(prj, [it], set(), None, result=(first, it.mesh))
            else:
                rest = [solid_ops._place(prj, p, it.palette, it, False, new=True) for p in pieces[1:]]
                done = [solid_ops._place(prj, pieces[0], it.palette, it, False), *rest]
            for kind, iid in done:
                out["buildings" if kind == "b" else "models"].append(iid)
    return out


# ---------------------------------------------------------------------------------------------- 3D Text to change later
TEXT_KEYS = {"text": str, "family": str, "bold": bool, "italic": bool, "align": str, "height": float, "depth": float}


def clean_texts(raw) -> dict:
    """{"m7": {settings, "pos", "right", "up", "made"}} from a file: only whole entries."""
    out = {}
    for key, e in (raw.items() if isinstance(raw, dict) else ()):
        if not (isinstance(key, str) and key[:1] == "m" and key[1:].isdigit() and isinstance(e, dict)):
            continue
        try:
            entry = {k: kind(e[k]) for k, kind in TEXT_KEYS.items()}
            entry["colour"] = [int(min(255, max(0, int(v)))) for v in e.get("colour", (90, 90, 90))][:3]
            for k, n in (("pos", 3), ("right", 3), ("up", 3), ("made", 16)):
                entry[k] = [float(v) for v in e[k]]
                if len(entry[k]) != n or not all(map(math.isfinite, entry[k])):
                    raise ValueError(k)
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if entry["text"].strip() and entry["height"] > 0 and len(entry["colour"]) == 3:
            out[key] = entry
    return out


def remember_text(prj, mid: int, settings: dict, pos, right, up) -> None:
    """Keep what the letters of model *mid* were made from (part of the step that made them)."""
    m = prj.model(mid)
    entry = {**{k: kind(settings[k]) for k, kind in TEXT_KEYS.items()},
             "colour": [int(v) for v in settings.get("colour", (90, 90, 90))],
             **{k: [float(x) for x in np.asarray(v, float).reshape(-1)]
                for k, v in (("pos", pos), ("right", right), ("up", up), ("made", m.matrix))}}
    panel_data.put(prj, checkpoint=False, texts={**(panel_data.get(prj, "texts") or {}), f"m{int(mid)}": entry})


def text_of(prj, mid: int) -> dict | None:
    return (panel_data.get(prj, "texts") or {}).get(f"m{int(mid)}")


def retext(prj, mid: int, settings: dict) -> None:
    """The same letters with other words, letter kind or size, where they stand now (one undo step)."""
    from . import sketchup_shapes as ss
    from .loaders import MeshPart

    m, e = prj.model(mid), text_of(prj, mid)
    if m is None or e is None:
        raise ValueError("Select 3D Text made with the 3D Text tool.")
    s = {**e, **settings}
    polys = ss.text_polygons(s["text"], s["family"], float(s["height"]), s["bold"], s["italic"], align=s["align"])
    if not polys:
        raise ValueError("There are no letters to make.")
    V, F = ss.text_mesh(polys, float(s["depth"]))
    V = ss.transform(V, ss.place_matrix(np.array(e["pos"]), np.array(e["right"]), np.array(e["up"])))
    moved = m.matrix @ np.linalg.inv(np.array(e["made"], float).reshape(4, 4))  # what was done to it since
    V = V @ moved[:3, :3].T + moved[:3, 3]
    with solid_ops._OneStep(prj):
        solid_ops._unique_for(prj, (), {mid})
        m = prj.model(mid)
        old = m.parts[0]
        solid_ops._set_model_parts(prj, m, [MeshPart(vertices=V, faces=np.asarray(F, np.int64), color=old.color,
                                                     name=old.name)])
        remember_text(prj, mid, s, e["pos"], e["right"], e["up"])
        texts = dict(panel_data.get(prj, "texts"))
        made = np.linalg.inv(moved) @ m.matrix
        texts[f"m{mid}"] = {**texts[f"m{mid}"], "made": [float(v) for v in made.reshape(-1)]}
        panel_data.put(prj, checkpoint=False, texts=texts)


def text_name(text: str) -> str:
    label = " ".join(str(text).split())
    return f"3D Text '{label[:24]}{'…' if len(label) > 24 else ''}'"


# ---------------------------------------------------------------------------------------------- north
def north_from_direction(dx: float, dy: float) -> float:
    """The Location's north (where the drawing's +Y points, clockwise from true north) when (dx, dy) is true north."""
    return (-math.degrees(math.atan2(float(dx), float(dy)))) % 360.0


def north_direction(north: float) -> np.ndarray:
    """Where true north is in the drawing."""
    a = math.radians(-float(north))
    return np.array([math.sin(a), math.cos(a)])


# ---------------------------------------------------------------------------------------------- slanted views
# name -> (standard view, degrees the plan is turned, slant of the depth lines, their length against the true one)
OBLIQUE = {
    "Cavalier 45°": ("Front", 0.0, 45.0, 1.0), "Cabinet 30°": ("Front", 0.0, 30.0, 0.5),
    "Cabinet 45°": ("Front", 0.0, 45.0, 0.5), "Cabinet 60°": ("Front", 0.0, 60.0, 0.5),
    "Military 45°": ("Top", 45.0, 90.0, 1.0), "Military 30°/60°": ("Top", 30.0, 90.0, 1.0),
}


def oblique_shear(name: str) -> tuple:
    """(sideways, up): the camera's view shear (VTK takes it off for each metre towards the eye). In the front views what
    lies behind goes right and up; in the military ones (a true plan) what is higher goes up."""
    view, _turn, slant, length = OBLIQUE[name]
    a, way = math.radians(slant), 1.0 if view == "Front" else -1.0
    return way * length * math.cos(a), way * length * math.sin(a)


# ---------------------------------------------------------------------------------------------- templates
def template_file(folder, name: str) -> Path:
    """The file of a template called *name*; ValueError: a name that can't be one."""
    name = " ".join(re.sub(r'[<>:"/\\|?*\x00-\x1f]+', " ", str(name)).split()).strip(" .")
    if not name:
        raise ValueError("Give the template a name.")
    return Path(folder) / f"{name[:80]}.ptsm"


def templates(folder) -> list[Path]:
    folder = Path(folder)
    return sorted(folder.glob("*.ptsm"), key=lambda p: p.stem.lower()) if folder.is_dir() else []
