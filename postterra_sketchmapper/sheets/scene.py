"""Gathers a design's geometry for drawing sheets (no Qt).

Buildings come from the building mesh, models from their world parts. Map photos, photo grounds, hidden layers and
the scan's own data are left out; terrain goes to the ground list. An *items* selection is
{"buildings": [ids], "models": [ids]}; ids that no longer exist are ignored.
"""
from __future__ import annotations

import weakref
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .edges import EdgeSet, feature_edges


@dataclass
class GeomItem:
    key: tuple  # ("b", id), ("m", id) or ("x", name)
    name: str
    tris: np.ndarray  # (T, 3, 3) world
    edges: EdgeSet
    base_z: float
    footprint: object = None
    door: dict | None = None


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
        return float(min(i.base_z for i in self.items)) if self.items else 0.0


_SOURCES: list = []
_CACHE: OrderedDict = OrderedDict()
_CACHE_MAX = 4


def register_geometry_source(fn: Callable) -> Callable[[], None]:
    _SOURCES.append(fn)
    _CACHE.clear()

    def unregister():
        if fn in _SOURCES:
            _SOURCES.remove(fn)
        _CACHE.clear()

    return unregister


def default_cut_height(scene: SceneGeometry, above: float = 1.2) -> float:
    return scene.lowest_base + above


def _is_terrain(m) -> bool:
    src = str(getattr(m, "source", ""))
    return src.startswith("sandbox:") or src == "auto:terrain"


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


def gather(prj, items: dict | None = None) -> SceneGeometry:
    hb, hm = prj.hidden_items()
    key = _cache_key(prj, items, [("b", i) for i in hb] + [("m", i) for i in hm])
    hit = _CACHE.get(key)
    if hit is not None and hit[0]() is prj:
        _CACHE.move_to_end(key)
        return hit[1]
    out = SceneGeometry()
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
                                      feature_edges(V, F), float(b.base_z), footprint=b.polygon))
    # models
    for m in prj.models:
        if m.id in hm or (wm is not None and m.id not in wm and not _is_terrain(m)):
            continue  # a selection limits items only: terrain always goes to the ground list
        src = str(getattr(m, "source", ""))
        if src.startswith("map-photo:"):
            continue
        if len(m.parts) == 1 and m.parts[0].name == "photo":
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
                        door={"design": src[7:]} if src.startswith("design:door_") else None)
        (out.ground if _is_terrain(m) else out.items).append(item)
    for fn in list(_SOURCES):
        try:
            out.items.extend(fn(prj, items) or [])
        except Exception:
            pass  # a broken extension source must not stop a drawing
    for it in out.items + out.ground:
        _freeze(it)
    _CACHE[key] = (weakref.ref(prj), out)
    while len(_CACHE) > _CACHE_MAX:
        _CACHE.popitem(last=False)
    return out
