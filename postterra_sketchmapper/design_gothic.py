"""The Gothic pieces of the design library: pointed (lancet) windows, a rose window, a pointed door, pinnacles, an
octagonal spire, a flying buttress and a spire roof. They sit in the Designs panel's usual tabs (each tip starts
"Gothic") and are built like the rest of designs.py: closed pieces gathered by colour into named parts.

Imported at the end of designs.py; adds its designs and builders to designs.DESIGNS, BY_KEY and BUILDERS (so it
works whichever of the two modules is imported first)."""
from __future__ import annotations

from shapely.geometry import Polygon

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
    for k in range(1, 5):  # saddle bars: the lead (iron) bars across the glass, below where the arch springs
        z = F + (spring - F) * k / 5
        if F + 0.03 < z < spring - 0.03:
            m.add(ds.LEAD, *ds.block(-w / 2 + F, mid - 0.012, z - 0.01, w / 2 - F, mid + 0.022, z + 0.01))
    ds._sill(m, w)


DESIGNS = (
    ds.Design("window_lancet", "Windows", "Lancet window", "wall",
              "Gothic lancet: a tall window with a pointed top, stained glass and lead bars, in a stone surround",
              (_P("width", "Width", 0.7, 0.3, 2.0), _P("height", "Height", 2.8, 0.8, 8.0),
               _P("depth", "Push in", 0.25, 0.05, 0.6, step=0.05))),
)
BUILDERS = {
    "window_lancet": _window_lancet,
}

ds.DESIGNS = ds.DESIGNS + DESIGNS
ds.BY_KEY.update({d.key: d for d in DESIGNS})
ds.BUILDERS.update(BUILDERS)
