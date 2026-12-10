"""Ready buildings for the design library (the "Buildings" kind of designs.py): a house, a two-storey house, a
bungalow, a modern villa, terrace houses, a shophouse, an apartment block, an office tower, a warehouse, a factory
and a kiosk, each put down with one click.

Each is a real, editable building: its footprint and walls, a roof design from the library, doors and windows
pushed into the walls (designs.cut_openings, all in one pass), a wall design, and balconies, canopies, awnings and
planters as component copies (placements with the same sizes share one component). It is all one undo step.

A recipe (plan()) lays a building out in its own axes: x across its front, y back from the front wall, z up, with
the origin at the middle of the bottom of the front wall. Sizes are metres."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from shapely import affinity
from shapely.geometry import Polygon, box
from shapely.geometry.polygon import orient

from . import designs as ds

THR = ds.THRESHOLD  # a door stands this far above the bottom of its wall
EDGE = 0.6  # metres kept between an opening and a wall's end (or a door)


@dataclass
class Plan:
    footprint: Polygon  # in the building's own axes
    height: float  # its walls (the eaves)
    roof: str | None  # a roof design, or None for a flat top
    roof_values: dict = field(default_factory=dict)
    walls: str | None = None  # a wall design
    openings: list = field(default_factory=list)  # [(key, values, axes)] doors and windows pushed into its walls
    extras: list = field(default_factory=list)  # [(key, values, axes)] hung on its walls or standing by it


def wall_axes(side: str, s: float, z: float, W: float, D: float) -> np.ndarray:
    """A door's or window's (or balcony's) axes on a wall of a W x D box: x along the wall (to the right seen from
    outside), y into the wall, z up. *s* is its middle: x for the front and back walls, y for the side walls."""
    if side == "front":
        u, n, o = (1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (s, 0.0, z)
    elif side == "back":
        u, n, o = (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (s, D, z)
    elif side == "left":
        u, n, o = (0.0, -1.0, 0.0), (-1.0, 0.0, 0.0), (-W / 2, s, z)
    elif side == "right":
        u, n, o = (0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (W / 2, s, z)
    else:
        raise ValueError(f"No wall called {side!r}.")
    a = np.eye(4)
    a[:3, 0], a[:3, 1], a[:3, 2], a[:3, 3] = u, -np.asarray(n), (0.0, 0.0, 1.0), o
    return a


def ground_axes(x: float, y: float, turn_deg: float = 0.0) -> np.ndarray:
    a = np.eye(4)
    t = math.radians(turn_deg)
    a[:2, :2] = [[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]]
    a[:3, 3] = (x, y, 0.0)
    return a


def row(a: float, b: float, size: float, gap: float = 0.8) -> list:
    """Middles of openings *size* wide spread evenly between *a* and *b* (their outer edges stay inside), at least
    *gap* apart; none when there is no room."""
    n = int((b - a + gap + 1e-9) // (size + gap))
    if n <= 0:
        return []
    step = (b - a) / n
    return [a + step * (i + 0.5) for i in range(n)]


class _Layout:
    """Collects a recipe's pieces."""

    def __init__(self, W, D):
        self.W, self.D = W, D
        self.openings, self.extras = [], []

    def hole(self, side, key, s, z, **values):
        self.openings.append((key, ds.design(key).values(values), wall_axes(side, s, z, self.W, self.D)))

    def holes(self, side, key, positions, z, **values):
        for s in positions:
            self.hole(side, key, s, z, **values)

    def hang(self, side, key, s, z, **values):
        self.extras.append((key, ds.design(key).values(values), wall_axes(side, s, z, self.W, self.D)))

    def stand(self, key, x, y, turn_deg=0.0, **values):
        self.extras.append((key, ds.design(key).values(values), ground_axes(x, y, turn_deg)))

    def plan(self, height, roof, roof_values=None, walls=None, footprint=None) -> Plan:
        fp = footprint if footprint is not None else box(-self.W / 2, 0.0, self.W / 2, self.D)
        return Plan(fp, height, roof, dict(roof_values or {}), walls, self.openings, self.extras)


def _sides(L: _Layout, key, z_list, size, gap=1.5, **values):
    """Windows along both side walls, on every floor in *z_list* (their sills)."""
    for side in ("left", "right"):
        for z in z_list:
            L.holes(side, key, row(EDGE + 0.2, L.D - EDGE - 0.2, size, gap), z, **values)


def _either_side(W, half_gap, size, gap=1.0):
    """Window middles along a front, left and right of a door that leaves *half_gap* each side of the middle."""
    left = row(-W / 2 + EDGE, -half_gap - EDGE, size, gap)
    return left + [-x for x in reversed(left)]


# =========================================================================== the recipes
def _house_gable(v):
    W, D, H = v["width"], v["depth"], v["height"]
    L = _Layout(W, D)
    L.hole("front", "door_panel", 0.0, THR, width=1.0, height=2.2, depth=0.2)
    if H >= 3.5:
        L.hang("front", "canopy", 0.0, 2.45, width=1.8, depth=1.0)
    else:
        L.hang("front", "sunshade", 0.0, 2.35, width=1.6, depth=0.8)
    win = dict(width=1.2, height=1.4, depth=0.2)
    L.holes("front", "window_casement", _either_side(W, 0.5, 1.2), 0.9, **win)
    L.holes("back", "window_casement", row(-W / 2 + EDGE, W / 2 - EDGE, 1.2, 1.2), 0.9, **win)
    _sides(L, "window_casement", [0.9], 1.2, **win)
    return L.plan(H, "roof_gable", {"pitch": v["pitch"]}, "wall_brick")


def _house_two(v):
    W, D, fh = v["width"], v["depth"], v["floor_height"]
    L = _Layout(W, D)
    L.hole("front", "door_panel", 0.0, THR, width=1.0, height=2.2, depth=0.2)
    L.hole("front", "door_sliding", 0.0, fh + THR, width=2.0, height=2.2, depth=0.15)
    L.hang("front", "balcony_glass", 0.0, fh, width=3.0, depth=1.2)
    win = dict(width=1.2, height=1.4, depth=0.2)
    for z in (0.9, fh + 0.9):
        L.holes("front", "window_casement", _either_side(W, 1.0, 1.2), z, **win)
        L.holes("back", "window_casement", row(-W / 2 + EDGE, W / 2 - EDGE, 1.2, 1.2), z, **win)
    _sides(L, "window_casement", [0.9, fh + 0.9], 1.2, **win)
    return L.plan(2 * fh, "roof_hip", {"pitch": v["pitch"]}, "wall_plaster")


def _bungalow(v):
    W, D, H = v["width"], v["depth"], v["height"]
    L = _Layout(W, D)
    L.hole("front", "door_double", 0.0, THR, width=1.8, height=min(2.4, H - 0.2), depth=0.2)
    win = dict(width=1.8, height=1.2, depth=0.15)
    L.holes("front", "window_sliding", _either_side(W, 0.9, 1.8), 1.0, **win)
    L.hole("back", "door_sliding", 0.0, THR, width=2.4, height=min(2.2, H - 0.3), depth=0.15)
    L.holes("back", "window_sliding", _either_side(W, 1.2, 1.8), 1.0, **win)
    _sides(L, "window_sliding", [1.0], 1.8, **win)
    for sx in (-1, 1):
        L.stand("planter", sx * 1.6, -0.9, width=0.8, height=0.5)
    return L.plan(H, "roof_hip", {"pitch": v["pitch"]}, "wall_timber")


def _villa(v):
    W, D, n, fh = v["width"], v["depth"], int(round(v["floors"])), v["floor_height"]
    L = _Layout(W, D)
    big = min(3.6, W / 2 - 1.2)
    xd = -W / 2 + 1.8
    L.hole("front", "door_glass", xd, THR, width=1.2, height=2.3, depth=0.15)
    L.hole("front", "door_sliding", W / 4, THR, width=big, height=min(2.6, fh - 0.4), depth=0.15)
    pic = dict(width=2.2, height=1.6, depth=0.15)
    L.holes("front", "window_picture", row(xd + 0.6 + EDGE, W / 4 - big / 2 - EDGE, 2.2), 0.8, **pic)
    for k in range(1, n):
        z = k * fh
        L.hole("front", "door_sliding", W / 4, z + THR, width=min(2.4, big), height=2.2, depth=0.15)
        L.hang("front", "balcony_glass", W / 4, z, width=min(3.4, big + 1.0), depth=1.4)
        L.holes("front", "window_picture", row(-W / 2 + EDGE, W / 4 - big / 2 - EDGE, 2.2), z + 0.7, **pic)
    for k in range(n):
        L.holes("back", "window_picture", row(-W / 2 + EDGE, W / 2 - EDGE, 2.2, 1.4), k * fh + 0.8, **pic)
    _sides(L, "window_picture", [k * fh + 0.8 for k in range(n)], 1.6, 2.5, width=1.6, height=1.6, depth=0.15)
    return L.plan(n * fh, "roof_parapet", {"parapet": 0.8, "thick": 0.25}, "wall_concrete")


def _terrace(v):
    n, uw, D = int(round(v["units"])), v["unit_width"], v["depth"]
    floors, fh = int(round(v["floors"])), v["floor_height"]
    W = n * uw
    L = _Layout(W, D)
    win = dict(width=1.2, height=1.4, depth=0.2)
    for u in range(n):
        cx = -W / 2 + (u + 0.5) * uw
        a, b = cx - uw / 4, cx + uw / 5
        L.hole("front", "door_panel", a, THR, width=0.9, height=2.1, depth=0.2)
        L.hang("front", "sunshade", a, 2.3, width=1.4, depth=0.8)
        L.hole("front", "window_casement", b, 0.9, **win)
        L.hole("back", "door_panel", -a + 2 * cx, THR, width=0.9, height=2.1, depth=0.2)
        L.hole("back", "window_casement", -b + 2 * cx, 0.9, **win)
        for k in range(1, floors):
            L.holes("front", "window_casement", [a, b], k * fh + 0.9, **win)
            L.holes("back", "window_casement", [-a + 2 * cx, -b + 2 * cx], k * fh + 0.9, **win)
    for side in ("left", "right"):
        for k in range(floors):
            L.hole(side, "window_casement", D / 2, k * fh + 0.9, **win)
    return L.plan(floors * fh, "roof_gable", {"pitch": v["pitch"]}, "wall_plaster")


def _shophouse(v):
    W, D, n, fh = v["width"], v["depth"], int(round(v["floors"])), v["floor_height"]
    L = _Layout(W, D)
    L.hole("front", "door_shutter", 0.0, THR, width=min(6.0, W - 1.2), height=min(5.0, fh - 0.6), depth=0.25)
    L.hang("front", "awning", 0.0, fh - 0.15, width=W - 0.4, depth=1.2)
    L.hole("back", "door_panel", 0.0, THR, width=1.0, height=2.2, depth=0.2)
    for k in range(1, n):
        L.holes("front", "window_arched", row(-W / 2 + EDGE, W / 2 - EDGE, 1.0, 0.9 if W >= 7 else 1.2),
                k * fh + 0.8, width=1.0, height=1.9, depth=0.2)
        L.holes("back", "window_louvre", row(-W / 2 + EDGE, W / 2 - EDGE, 0.9, 1.2), k * fh + 0.9,
                width=0.9, height=1.4, depth=0.15)
    return L.plan(n * fh, "roof_parapet", {"parapet": 1.0, "thick": 0.2}, "wall_plaster")


def _apartment(v):
    W, D, n, fh = v["width"], v["depth"], int(round(v["floors"])), v["floor_height"]
    L = _Layout(W, D)
    bays = max(3, int(W // 4.0))
    xs = [-W / 2 + (i + 0.5) * W / bays for i in range(bays)]
    mid = min(range(bays), key=lambda i: abs(xs[i]))
    win = dict(width=1.8, height=1.2, depth=0.15)
    for i, x in enumerate(xs):
        if i == mid:
            L.hole("front", "door_glass", x, THR, width=2.0, height=2.3, depth=0.15)
            L.hang("front", "canopy", x, 2.6, width=3.0, depth=1.5)
        else:
            L.hole("front", "window_sliding", x, 0.9, **win)
    for k in range(1, n):
        z = k * fh
        for i, x in enumerate(xs):
            if i % 2 == 0:
                L.hole("front", "door_sliding", x, z + THR, width=2.0, height=2.2, depth=0.15)
                L.hang("front", "balcony_rail", x, z, width=min(2.8, W / bays - 0.4), depth=1.2)
            else:
                L.hole("front", "window_sliding", x, z + 0.9, **win)
    for k in range(n):
        L.holes("back", "window_sliding", xs, k * fh + 0.9, **win)
    for side in ("left", "right"):
        for k in range(n):
            L.hole(side, "window_louvre", D / 2, k * fh + 0.9, width=0.6, height=1.2, depth=0.15)
    return L.plan(n * fh, "roof_parapet", {"parapet": 1.1, "thick": 0.25}, "wall_tiles")


def _office(v):
    W, D, n, fh = v["width"], v["depth"], int(round(v["floors"])), v["floor_height"]
    L = _Layout(W, D)
    dh = min(2.8, fh - 0.4)
    for x in (-1.3, 1.3):
        L.hole("front", "door_glass", x, THR, width=2.4, height=dh, depth=0.15)
    L.hang("front", "canopy", 0.0, dh + 0.3, width=6.0, depth=2.5)
    shop = dict(width=3.0, height=min(3.0, fh - 0.6), depth=0.15)
    L.holes("front", "window_shop", _either_side(W, 2.5, 3.0, 0.6), 0.3, **shop)
    L.hole("back", "door_glass", 0.0, THR, width=1.2, height=2.3, depth=0.15)
    return L.plan(n * fh, "roof_parapet", {"parapet": 1.2, "thick": 0.3}, "wall_curtain")


def _warehouse(v):
    W, D, H = v["width"], v["depth"], v["height"]
    L = _Layout(W, D)
    sw, sh = min(6.0, W / 4), min(5.0, H - 1.5)
    for x in (-W / 4, W / 4):
        L.hole("front", "door_shutter", x, THR, width=sw, height=sh, depth=0.25)
    L.hole("front", "door_panel", 0.0, THR, width=1.0, height=2.2, depth=0.2)
    L.hole("back", "door_shutter", 0.0, THR, width=sw, height=sh, depth=0.25)
    _sides(L, "window_louvre", [H - 1.6], 2.0, 3.0, width=2.0, height=0.9, depth=0.15)
    return L.plan(H, "roof_gable", {"pitch": v["pitch"]}, "wall_zinc")


def _factory(v):
    W, D, H = v["width"], v["depth"], v["height"]
    L = _Layout(W, D)
    gw, gh = min(6.0, W / 4 - 0.5), min(3.5, H - 1.0)
    for x in (-W / 4, W / 4):
        L.hole("front", "door_garage", x, THR, width=gw, height=gh, depth=0.15)
    L.hole("front", "door_panel", 0.0, THR, width=1.0, height=2.2, depth=0.2)
    L.hole("back", "door_garage", 0.0, THR, width=gw, height=gh, depth=0.15)
    win = dict(width=1.2, height=1.4, depth=0.2)
    for sx in (-1, 1):  # between the doors and the ends
        L.holes("front", "window_casement", [sx * x for x in row(W / 4 + gw / 2 + EDGE, W / 2 - EDGE, 1.2, 1.0)],
                1.2, **win)
    _sides(L, "window_casement", [1.2], 1.2, 1.8, **win)
    return L.plan(H, "roof_sawtooth", {"pitch": 25, "spacing": v["spacing"]}, "wall_concrete")


def _kiosk(v):
    W, D, H = v["width"], v["depth"], v["height"]
    L = _Layout(W, D)
    L.hole("front", "window_sliding", 0.0, 1.0, width=min(4.0, W - 1.0), height=1.0, depth=0.15)
    L.hang("front", "awning", 0.0, H - 0.15, width=W - 0.4, depth=1.0)
    L.hole("right", "door_glass", D / 2, THR, width=0.9, height=min(2.1, H - 0.3), depth=0.15)
    return L.plan(H, "roof_pyramid", {"pitch": 30}, "wall_bamboo")


RECIPES = {"house_gable": _house_gable, "house_two": _house_two, "bungalow": _bungalow, "villa": _villa,
           "terrace": _terrace, "shophouse": _shophouse, "apartment": _apartment, "office": _office,
           "warehouse": _warehouse, "factory": _factory, "kiosk": _kiosk}


def plan(key: str, values=None) -> Plan:
    """The building design *key* laid out in its own axes, at these sizes."""
    d = ds.design(key)
    if d.place != "site" or key not in RECIPES:
        raise ValueError(f"{d.name} is not a ready building.")
    return RECIPES[key](d.values(values))


def pose(position, turn_deg: float = 0.0) -> np.ndarray:
    """4x4: the building's own axes at *position* (its front-bottom middle), turned *turn_deg* about z."""
    a = ground_axes(0.0, 0.0, turn_deg)
    a[:3, 3] = np.asarray(position, float)[:3]
    return a


def size_of(key: str, values=None) -> tuple:
    """(footprint ring (N, 2) in its own axes, wall height) of a building design, for its ghost."""
    p = plan(key, values)
    return np.asarray(p.footprint.exterior.coords)[:, :2], p.height


@lru_cache(maxsize=None)
def _texture(key: str):
    """A wall design's texture, one for all the ready buildings (a project saves its picture once)."""
    from .project import SurfaceTexture

    img, tw, th = ds.wall_material(key)
    return SurfaceTexture(img, tw, th, ds.design(key).name)


@lru_cache(maxsize=None)
def _roof_texture(roof):
    """A real roof for a ready building: clay tiles on a pitched roof, concrete on a flat one."""
    from .project import SurfaceTexture
    from .texturing import preset_texture

    name = "Concrete" if roof in (None, "roof_parapet") else "Roof tiles"
    img, tw, th = preset_texture(name)
    return SurfaceTexture(img, tw, th, name)


def place_building(prj, key: str, position, values=None, turn_deg: float = 0.0, textured: bool = True):
    """Put the ready building *key* at *position* (the middle of the bottom of its front wall), turned *turn_deg*:
    a new building with its roof, doors and windows pushed in, wall design, balconies and the rest, in one undo
    step. *textured*: real textures on its roof and on its doors, windows and the rest (timber, glass, metal ...),
    else plain colours. Returns (building, groups, skipped openings)."""
    from dataclasses import replace

    from . import roofs
    from .outlines import Building
    from .project import _with_solid
    from .solid import Solid

    d = ds.design(key)
    p = plan(key, values)
    M = pose(position, turn_deg)
    poly = orient(affinity.affine_transform(p.footprint, [M[0, 0], M[0, 1], M[1, 0], M[1, 1], M[0, 3], M[1, 3]]), 1.0)
    base = float(M[2, 3])
    openings = [(k, M @ a, v) for k, v, a in p.openings]
    extras = [(k, M @ a, v) for k, v, a in p.extras]
    s, skipped = ds.cut_openings(Solid.from_prism(poly, base, base + p.height), openings)  # the walls
    roof = roofs.build(ds.roof_spec(p.roof, p.roof_values), poly, base + p.height) if p.roof else None  # its roof
    prj.checkpoint()
    try:
        b = Building(polygon=poly, base_z=base, roof_z=base + p.height,
                     id=max((x.id for x in prj.buildings), default=0) + 1, layer=prj.current_layer, name=d.name)
        b = replace(_with_solid(b, s), roof=roof)
        prj.buildings.append(b)
        if p.walls:
            prj.building_textures.setdefault(b.id, {})["walls"] = _texture(p.walls)
        if textured:
            prj.building_textures.setdefault(b.id, {})["roof"] = _roof_texture(p.roof)
        gone = {id(x) for x in skipped}
        groups = [ds.add_copy(prj, k, v, a, after=False, textured=textured)
                  for (k, a, v) in (o for o in openings if id(o) not in gone)]
        groups += [ds.add_copy(prj, k, v, a, after=False, textured=textured) for k, a, v in extras]
        prj._tidy_groups()
        prj._rebuild()
        b = prj.building(b.id)  # as built (its top takes in the roof)
    except Exception:
        prj.undo()
        prj._redo.pop() if prj._redo else None
        raise
    return b, groups, skipped


# =========================================================================== its tile
ROOF_TILE, ROOF_FLAT = (178, 84, 58), (196, 196, 190)


def preview(key: str, values=None) -> list:
    """[(V, F, colour)] of the building design for its tile: its faces (walls in its wall design's colour) and
    the models of its doors, windows, balconies and the rest."""
    p = plan(key, values)
    s = ds.roof_solid(p.footprint, p.roof, p.roof_values, 0.0, p.height)
    openings = [(k, a, v) for k, v, a in p.openings]
    s, skipped = ds.cut_openings(s, openings)
    V, F, faces = s.triangles()
    up = s.roof_faces()[faces]
    wall = tuple(int(c) for c in ds.wall_material(p.walls)[0].reshape(-1, 3).mean(axis=0)) if p.walls \
        else (226, 220, 206)
    out = [(V, F[~up], wall), (V, F[up], ROOF_FLAT if p.roof in (None, "roof_parapet") else ROOF_TILE)]
    built = {}
    gone = {id(x) for x in skipped}
    for k, a, v in [o for o in openings if id(o) not in gone] + [(k, a, v) for k, v, a in p.extras]:
        sig = (k, ds.values_text(v))
        if sig not in built:
            built[sig] = ds.build(k, v)
        for part in built[sig]:
            out.append((np.asarray(part.vertices) @ a[:3, :3].T + a[:3, 3], np.asarray(part.faces), part.color))
    return out
