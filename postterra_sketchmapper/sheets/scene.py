"""Gathers a design's geometry for drawing sheets (no Qt).

Buildings come from the building mesh, models from their world parts. Map photos, photo grounds, hidden layers and
the scan's own data are left out; terrain goes to the ground list. An *items* selection is
{"buildings": [ids], "models": [ids]} (other keys, such as "rooms", are for geometry sources); ids that no longer
exist are ignored.

The floor level (``SceneGeometry.lowest_base``, the ±0.00 of every view and 1.2 m below a plan's cut) is the lowest
``base_z`` of the buildings and rooms (decision 5); without any, of the other items but the trees Auto 3D model
makes (source "auto:trees"); with only trees, theirs.
"""
from __future__ import annotations

import sys
import weakref
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .. import group_tags
from .edges import EdgeSet, feature_edges


TREES = "auto:trees"  # the source of the trees model Auto 3D model makes


@dataclass
class GeomItem:
    key: tuple  # ("b", id), ("m", id) or ("x", name); ("x", "rooms:...") is a level of rooms
    name: str
    tris: np.ndarray  # (T, 3, 3) world
    edges: EdgeSet
    base_z: float
    footprint: object = None  # a shapely Polygon (world XY) of what the item stands on, or None
    door: dict | None = None
    source: str = ""  # a model's source (e.g. "design:door_panel", "auto:trees")
    tag: str | None = None  # the tag (layer) it is on, None when its source does not say


def is_tree(item) -> bool:
    """The trees model Auto 3D model makes: drawn, but never a floor level, a level mark or a chain stop."""
    return str(getattr(item, "source", "") or "") == TREES


def is_floor(item) -> bool:
    """A typed building or a level of rooms: what a view's floor level (and so a plan's cut height) comes from."""
    key = getattr(item, "key", None)
    if not isinstance(key, tuple) or len(key) != 2:
        return False
    return key[0] == "b" or (key[0] == "x" and str(key[1]).startswith("rooms:"))


def floor_level(items) -> float:
    """The lowest base_z of the floors (buildings and rooms), else of the items but trees, else of all; 0 for none."""
    items = list(items)
    for pick in ([i for i in items if is_floor(i)], [i for i in items if not is_tree(i)], items):
        zs = [float(i.base_z) for i in pick]
        zs = [z for z in zs if np.isfinite(z)]
        if zs:
            return min(zs)
    return 0.0


@dataclass
class SceneGeometry:
    """What a drawing is made from. A scene is shared by the cache: treat it and its arrays as read-only."""
    items: list = field(default_factory=list)
    ground: list = field(default_factory=list)

    def _use(self, exclude_doors):
        return [i for i in self.items if not (exclude_doors and i.door)]

    def tris(self, exclude_doors: bool = False) -> np.ndarray:
        parts = [i.tris for i in self._use(exclude_doors) if len(i.tris)]
        return np.concatenate(parts) if parts else np.zeros((0, 3, 3))

    def edges(self, exclude_doors: bool = False) -> EdgeSet:
        return EdgeSet.concat([i.edges for i in self._use(exclude_doors)])

    def bounds(self):
        t = self.tris()
        if len(t) == 0:
            return None
        p = t.reshape(-1, 3)
        return p.min(0), p.max(0)

    @property
    def lowest_base(self) -> float:
        """The floor level (scene.floor_level): the ±0.00 of every view; a plan cuts 1.2 m above it."""
        return floor_level(self.items)


_SOURCES: list = []
_CACHE: OrderedDict = OrderedDict()
_CACHE_MAX = 4


def forget() -> None:
    """The designs kept from the last drawings go: another file is opened."""
    _CACHE.clear()


def register_geometry_source(fn: Callable) -> Callable[[], None]:
    _SOURCES.append(fn)
    _CACHE.clear()

    def unregister():
        if fn in _SOURCES:
            _SOURCES.remove(fn)
        _CACHE.clear()

    return unregister


def note(what: str, e: BaseException) -> None:
    """One line on stderr for an extension (or annotation) that failed and was left out of a drawing."""
    why = " ".join(str(e).split())
    print(f"PostTerra sheets: {what}: {type(e).__name__}: {why}", file=sys.stderr)


def default_cut_height(scene: SceneGeometry, above: float = 1.2) -> float:
    return scene.lowest_base + above


def _is_terrain(m) -> bool:
    src = str(getattr(m, "source", ""))
    return src.startswith("sandbox:") or src == "auto:terrain"


def is_photo(m) -> bool:
    """A map photo or a photo laid on the ground: never part of a drawing's geometry."""
    return str(getattr(m, "source", "")).startswith("map-photo:") or (len(m.parts) == 1 and m.parts[0].name == "photo")


def _wanted(items, kind):
    if items is None:
        return None
    return {int(i) for i in items.get(kind, [])}


def _fingerprint(prj):
    return (tuple((b.id, id(b)) for b in prj.buildings),
            tuple((m.id, id(m), str(m.layer), np.asarray(m.matrix).tobytes()) for m in prj.models),
            id(prj.building_mesh))


def _cache_key(prj, items, hidden):
    it = None if items is None else tuple(sorted((str(k), tuple(sorted(map(str, v)))) for k, v in items.items()))
    return (id(prj), prj._rev, it, tuple(sorted(hidden)), len(_SOURCES), _fingerprint(prj))


def _freeze(item):
    for arr in (item.tris, item.edges.a, item.edges.b, item.edges.c1, item.edges.c2, item.edges.hard):
        if isinstance(arr, np.ndarray):
            arr.flags.writeable = False


def gather(prj, items: dict | None = None, hidden: tuple | None = None) -> SceneGeometry:
    """*hidden*: (building ids, model ids) to leave out in place of what the project hides now."""
    hb, hm = prj.hidden_items() if hidden is None else hidden
    key = _cache_key(prj, items, [("b", i) for i in hb] + [("m", i) for i in hm])
    hit = _CACHE.get(key)
    if hit is not None and hit[0]() is prj:
        _CACHE.move_to_end(key)
        return hit[1]
    out = SceneGeometry()
    tag_b, tag_m = group_tags.shown(prj)
    wb, wm = _wanted(items, "buildings"), _wanted(items, "models")
    # buildings
    bm = prj.building_mesh if prj.building_mesh is not None else prj._building_mesh_now()
    if bm is not None and len(bm.faces):
        for b in prj.buildings:
            if b.id in hb or (wb is not None and b.id not in wb):
                continue
            sel = np.asarray(bm.building_ids) == b.id
            if not sel.any():
                continue
            F = np.asarray(bm.faces)[sel]
            V = np.asarray(bm.vertices, float)
            out.items.append(GeomItem(("b", b.id), getattr(b, "name", "") or f"Building {b.id}", V[F],
                                      feature_edges(V, F), float(b.base_z), footprint=b.polygon,
                                      tag=tag_b.get(b.id, str(b.layer))))
    # models
    for m in prj.models:
        if m.id in hm or (wm is not None and m.id not in wm and not _is_terrain(m)):
            continue  # a selection limits items only: terrain always goes to the ground list
        src = str(getattr(m, "source", ""))
        if is_photo(m):
            continue
        Vs, Fs, off = [], [], 0
        for _n, v, f, *_rest in m.world_parts():
            v = np.asarray(v, float).reshape(-1, 3)
            f = np.asarray(f, np.int64).reshape(-1, 3)
            if len(f) == 0:
                continue
            Vs.append(v)
            Fs.append(f + off)
            off += len(v)
        if not Vs:
            continue
        V, F = np.vstack(Vs), np.vstack(Fs)
        fin = np.isfinite(V[F]).all(axis=(1, 2))
        F = F[fin]
        if len(F) == 0:
            continue
        item = GeomItem(("m", m.id), m.name, V[F], feature_edges(V, F), float(V[F].reshape(-1, 3)[:, 2].min()),
                        door={"design": src[7:]} if src.startswith("design:door_") else None, source=src,
                        tag=tag_m.get(m.id, str(m.layer)))
        (out.ground if _is_terrain(m) else out.items).append(item)
    for fn in list(_SOURCES):
        try:
            out.items.extend(fn(prj, items) or [])
        except Exception as e:  # a broken extension source must not stop a drawing
            note(f"geometry source {getattr(fn, '__name__', fn)!s} left out", e)
    for it in out.items + out.ground:
        _freeze(it)
    _CACHE[key] = (weakref.ref(prj), out)
    while len(_CACHE) > _CACHE_MAX:
        _CACHE.popitem(last=False)
    return out
