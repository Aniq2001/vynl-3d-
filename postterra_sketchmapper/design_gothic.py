"""The Gothic pieces of the design library: pointed (lancet) windows, a rose window, a pointed door, pinnacles, an
octagonal spire, a flying buttress and a spire roof. They sit in the Designs panel's usual tabs (each tip starts
"Gothic") and are built like the rest of designs.py: closed pieces gathered by colour into named parts.

Imported at the end of designs.py; adds its designs and builders to designs.DESIGNS, BY_KEY and BUILDERS (so it
works whichever of the two modules is imported first)."""
from __future__ import annotations

import math

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import Polygon, box

from . import designs as ds
from .solid import _polygons

_P = ds.Param
F = 0.07  # the stone surround of a pointed opening


def _add_all(m, colour, geom, y0: float, y1: float, piece: str | None = None):
    """Every polygon of *geom* (drawn in (x, z) as seen from the front) given depth from y0 to y1."""
    for poly in _polygons(geom):
        m.add(colour, *ds.front_profile(poly, y0, y1), piece=piece)


# =========================================================================== windows
def _window_lancet(m, v):
    w, h, d = v["width"], v["height"], v["depth"]
    ring, spring, _rise = ds._pointed_ring(w, h, ds.ARCH_RATIO["window_lancet"])
    outer = Polygon(ring)
    inner = outer.buffer(-F, join_style=2)
    _add_all(m, ds.STONE, outer.difference(inner), 0.02, max(0.06, d - 0.01), piece="frame")
    mid = d * 0.5
    _add_all(m, ds.STAINED_GLASS, inner, mid, mid + 0.01, piece="glass")
    for k in (1, 2):  # two saddle bars: the lead (iron) bars across the glass, below where the arch springs
        z = F + (spring - F) * k / 3
        if F + 0.03 < z < spring - 0.03:
            m.add(ds.LEAD, *ds.block(-w / 2 + F, mid - 0.012, z - 0.01, w / 2 - F, mid + 0.022, z + 0.01))
    ds._sill(m, w)


def _window_twin_lancet(m, v):
    """Plate tracery: two pointed lights (k 1.25) side by side and a round eye over them, cut through a stone plate
    inside one pointed arch (k 1)."""
    w, h, d = v["width"], v["height"], v["depth"]
    b, k_light = 0.1, 1.25  # the mullion between the lights, the lights' sharpness
    ring, spring, rise = ds._pointed_ring(w, h, ds.ARCH_RATIO["window_twin_lancet"])
    outer = Polygon(ring)
    inner = outer.buffer(-F, join_style=2)
    wi = w - 2 * F
    a = (wi - b) / 2  # each light's width
    tall = spring + min(a * math.sqrt(k_light - 0.25), 0.6 * rise)  # a low, wide window gets blunter lights
    lights = [Polygon(ds._pointed_ring(a, tall, k_light)[0] + (sx * (a + b) / 2, 0.0)) for sx in (-1, 1)]
    K, ac = 1.0, wi / 2  # the eye touches the inner arch and both lights (taken on the centrelines)
    rho = wi * (K - 0.25) / (2 * K + k_light)
    up = math.sqrt((k_light * ac + rho) ** 2 - (k_light * ac) ** 2)
    eye = ds.circle(0.0, spring + up, rho - b / 2, 32)
    holes = shapely.unary_union(lights).intersection(inner)
    if 2 * (rho - b / 2) >= 0.12 and inner.contains(eye.buffer(b / 2)):  # stone at least b/2 round it
        holes = holes.union(eye)
    _add_all(m, ds.STONE, outer.difference(inner), 0.02, max(0.06, d - 0.01), piece="frame")
    _add_all(m, ds.STONE, inner.difference(holes), 0.02, d * 0.5, piece="tracery")
    _add_all(m, ds.STAINED_GLASS, holes, d * 0.5, d * 0.5 + 0.01, piece="glass")
    ds._sill(m, w)


def rose_layout(w: float, h: float, lights: int) -> tuple:
    """(roundels, lights): the glass holes of a rose window *w* x *h* in its (x, z), centred at (0, h/2): 2N round
    roundels touching the frame and N pointed lights fanning out from the hub. N is *lights*, lowered (down to 6)
    while a light's head would be under 0.30 m wide. Laid out for a circle, then stretched to an oval."""
    D = min(w, h)
    f, b = max(0.08, D / 30), max(0.05, D / 33)
    R = D / 2 - f
    N = max(6, int(round(lights)))

    def roundel_r(n):
        s = math.sin(math.pi / (2 * n))
        return R * s / (1 + s)

    while N > 6 and 2 * (R - 2 * roundel_r(N)) * math.sin(math.pi / N) - b < 0.30:
        N -= 1
    rho = roundel_r(N)
    roundels = []
    if rho - b / 2 > 0.01:
        for j in range(2 * N):
            t = j * math.pi / N
            roundels.append(ds.circle((R - rho) * math.cos(t), (R - rho) * math.sin(t), rho - b / 2, 20))
    hub = max(0.16 * R, (b + 0.15) / (2 * math.sin(math.pi / N)))
    r1 = R - 2 * rho
    out = []
    if r1 - hub > 0.02:
        sn = math.sin(math.pi / N)
        head = 2 * r1 * sn - b
        if r1 - hub > 0.1:
            ring = ds._pointed_ring(head, r1 - hub, 1.0)[0]
        else:  # a small rose: the hub leaves room only for a pointed tip
            ring = np.array([[-head / 2, 0.0], [head / 2, 0.0], [0.0, r1 - hub]])
        r = hub + ring[:, 1]  # along the light, out from the middle
        u = ring[:, 0] / (head / 2) * np.maximum(0.0, r * sn - b / 2)  # across: tapering with its sector
        for j in range(N):
            t = (j + 0.5) * 2 * math.pi / N
            out.append(Polygon(np.column_stack([r * math.cos(t) - u * math.sin(t), r * math.sin(t) + u * math.cos(t)])))
    sx, sy = w / D, h / D

    def place(p):
        return affinity.translate(affinity.scale(p, sx, sy, origin=(0.0, 0.0)), 0.0, h / 2)

    return [place(p) for p in roundels], [place(p) for p in out]


def _window_rose(m, v):
    w, h, d = v["width"], v["height"], v["depth"]
    D = min(w, h)
    f = max(0.08, D / 30)
    outer = Polygon(ds.opening_outline("window_rose", w, h))
    inner = outer.buffer(-f, join_style=2)
    roundels, lights = rose_layout(w, h, v["lights"])
    holes = shapely.unary_union(roundels + lights).intersection(inner)
    _add_all(m, ds.STONE, outer.difference(inner), 0.02, max(0.06, d - 0.01), piece="frame")
    _add_all(m, ds.STONE, inner.difference(holes), 0.02, d * 0.5, piece="tracery")
    _add_all(m, ds.STAINED_GLASS, inner, d * 0.5, d * 0.5 + 0.01, piece="glass")


# =========================================================================== doors
ORDER = 0.15  # how far each stone order of a portal steps in
DOORWAY = 0.5  # the narrowest doorway the orders may leave


def _door_opening(outer: Polygon, w: float, inset: float) -> Polygon:
    """The doorway *inset* in from a door's *outer* outline at the sides and over the arch, still on the floor."""
    if inset <= 0:
        return outer
    return outer.buffer(-inset, join_style=2).union(box(-w / 2 + inset, -0.01, w / 2 - inset, inset + 0.05))         .intersection(outer)


def _door_pointed(m, v):
    """A plank door under a pointed arch, in a stone frame, with *orders*: stone rings stepped back into the
    doorway (a church portal), each ORDER further in and further back."""
    w, h, d = v["width"], v["height"], v["depth"]
    f = 0.1
    ring, spring, _rise = ds._pointed_ring(w, h, ds.ARCH_RATIO["door_pointed"])
    outer = Polygon(ring)
    _add_all(m, ds.STONE, outer.difference(_door_opening(outer, w, f)), 0.02, max(0.06, d - 0.01), piece="frame")
    n = 0
    for i in range(1, int(round(v["orders"])) + 1):
        if w - 2 * ORDER * i < DOORWAY - 1e-9:
            break
        rim = _door_opening(outer, w, ORDER * (i - 1)).difference(_door_opening(outer, w, ORDER * i))
        if rim.is_empty or rim.geom_type != "Polygon":
            break
        _add_all(m, ds.STONE, rim, d * i / (int(round(v["orders"])) + 1), d, piece="orders")
        n = i
    inset = max(f, ORDER * n)
    leaf = _door_opening(outer, w, inset)
    lw = w - 2 * inset
    front = d * 0.5 if n <= 1 else d * n / (int(round(v["orders"])) + 1)
    m.add(ds.WOOD, *ds.front_profile(leaf, front, front + 0.05))
    k = max(2, int(round(lw / 0.15)))
    for i in range(1, k):  # the joints between the planks
        x = -lw / 2 + i * lw / k
        strip = leaf.intersection(box(x - 0.008, 0.0, x + 0.008, h))
        if strip.geom_type == "Polygon" and strip.area > 1e-6:
            m.add(ds.WOOD_DARK, *ds.front_profile(strip, front - 0.006, front))
    for z in (0.35, max(0.5, min(h * 0.5, spring - 0.15))):  # iron straps
        m.add(ds.DARK, *ds.block(-lw / 2, front - 0.012, z, lw / 2 - 0.02, front, z + 0.05))
    m.add(ds.BRASS, *ds.block(lw / 2 - 0.2, front - 0.06, 1.0, lw / 2 - 0.14, front, 1.08))


DESIGNS = (
    ds.Design("window_lancet", "Windows", "Lancet window", "wall",
              "Gothic lancet: a tall window with a pointed top, stained glass and lead bars, in a stone surround",
              (_P("width", "Width", 0.7, 0.3, 2.0), _P("height", "Height", 2.8, 0.8, 8.0),
               _P("depth", "Push in", 0.25, 0.05, 0.6, step=0.05))),
    ds.Design("window_twin_lancet", "Windows", "Twin lancets", "wall",
              "Gothic twin lancets: two pointed lights and a round eye under one pointed arch (plate tracery)",
              (_P("width", "Width", 1.4, 0.9, 4.0), _P("height", "Height", 2.9, 1.6, 9.0),
               _P("depth", "Push in", 0.25, 0.05, 0.6, step=0.05))),
    ds.Design("window_rose", "Windows", "Rose window", "wall",
              "Gothic rose window: a round window of stone tracery, pointed lights round a hub and a ring of roundels",
              (_P("width", "Width", 2.4, 1.0, 8.0), _P("height", "Height", 2.4, 1.0, 8.0),
               _P("depth", "Push in", 0.3, 0.05, 0.8, step=0.05),
               _P("lights", "Lights", 12, 6, 24, step=1, unit="", decimals=0))),
    ds.Design("door_pointed", "Doors", "Pointed door", "wall",
              "Gothic pointed door: a plank door with iron straps under a pointed arch, with stone orders stepped "
              "back into the doorway",
              (_P("width", "Width", 1.2, 0.8, 3.0), _P("height", "Height", 2.8, 2.0, 5.0),
               _P("depth", "Push in", 0.3, 0.05, 0.8, step=0.05),
               _P("orders", "Orders", 1, 0, 3, step=1, unit="", decimals=0))),
)
BUILDERS = {
    "window_lancet": _window_lancet, "window_twin_lancet": _window_twin_lancet, "window_rose": _window_rose,
    "door_pointed": _door_pointed,
}

ds.DESIGNS = ds.DESIGNS + DESIGNS
ds.BY_KEY.update({d.key: d for d in DESIGNS})
ds.BUILDERS.update(BUILDERS)
