"""The Sarawak kinds of the design library: ready-made pieces of the hard parts of Sarawak buildings (longhouses,
Malay houses and mosques, Chinese temples and shophouses, colonial buildings, churches), so nobody models a curved
temple roof, an onion dome or a carved roof board by hand. Each group of pieces lives in its own module (GROUPS) and
registers itself here with register(); this module holds what they share: the colours of Sarawak building materials
and motifs, and lathe() for round pieces (domes, finials, drums, posts).

Built like the rest of designs.py: closed pieces gathered by colour into named parts; x across, y away from the
front (into the wall for wall pieces), z up, from the piece's bottom (front-bottom) middle. Imported at the end of
design_church.py, after the Church pieces (so the library comes out the same whichever module is imported first)."""
from __future__ import annotations

import importlib
import math

import numpy as np

from . import design_church as dc
from . import designs as ds

# the Sarawak kinds, in the order they come after Church in the Designs panel (register() adds each one when its
# first piece is registered)
KINDS = ("Longhouse", "Mosque & Malay", "Chinese", "Colonial", "Modern", "A-Frame & Framing")

# the colours of Sarawak building materials and motifs (each has a word, so its part is named for what it is)
BELIAN = (78, 52, 36)  # ironwood, dark with age
TIMBER_LIGHT = (176, 128, 80)  # newer sawn timber
ATAP = (150, 128, 84)  # dry nipa / sago palm thatch
BAMBOO = (196, 170, 104)
GOLD = (212, 170, 60)  # gilded domes and finials
COPPER = (184, 115, 51)
LACQUER_RED = (170, 32, 30)  # Chinese temple pillars and doors
GLAZED_GREEN = (46, 120, 80)  # glazed roof tiles
GLAZED_YELLOW = (222, 170, 40)
GRANITE = (150, 148, 144)
TERRACOTTA = (176, 90, 60)
LIME_WHITE = (244, 242, 236)  # lime-washed walls and plaster mouldings
CAST_IRON = (48, 50, 54)
MOTIF_BLACK, MOTIF_WHITE = (24, 24, 26), (240, 238, 230)  # Orang Ulu and Iban painted motifs
MOTIF_YELLOW, MOTIF_RED = (232, 186, 40), (180, 40, 36)
BARK = (112, 92, 70)  # tree-bark wall sheets
RATTAN = (186, 150, 96)  # rattan lashings and woven mats
MATTE_BLACK = (42, 46, 52)  # matte black standing-seam metal cladding
GALV_STEEL = (194, 200, 206)  # bright galvanized C-purlin and hollow structural steel
WORDS = {
    BELIAN: "belian", TIMBER_LIGHT: "timber", ATAP: "atap thatch", BAMBOO: "bamboo", GOLD: "gold", COPPER: "copper",
    LACQUER_RED: "red lacquer", GLAZED_GREEN: "green tiles", GLAZED_YELLOW: "yellow tiles", GRANITE: "granite",
    TERRACOTTA: "terracotta", LIME_WHITE: "lime white", CAST_IRON: "cast iron", MOTIF_BLACK: "black paint",
    MOTIF_WHITE: "white paint", MOTIF_YELLOW: "yellow paint", MOTIF_RED: "red paint", BARK: "bark",
    RATTAN: "rattan", MATTE_BLACK: "matte black steel", GALV_STEEL: "galvanized steel",
}
# the kind of surface (design_materials.pattern) of each colour: its real texture when placed
ROLES = {
    BELIAN: "belian", TIMBER_LIGHT: "timber", ATAP: "thatch", BAMBOO: "bamboo", GOLD: "gold", COPPER: "copper",
    LACQUER_RED: "lacquer", GLAZED_GREEN: "glazed", GLAZED_YELLOW: "glazed", GRANITE: "granite",
    TERRACOTTA: "terracotta", LIME_WHITE: "plaster", CAST_IRON: "iron", MOTIF_BLACK: "paint", MOTIF_WHITE: "paint",
    MOTIF_YELLOW: "paint", MOTIF_RED: "paint", BARK: "bark", RATTAN: "rattan",
    MATTE_BLACK: "standing_seam", GALV_STEEL: "galvanized",
}
COLOURS = tuple(WORDS)

# the modules of the pieces, in the catalogue's order (each calls register() at its end)
GROUPS: tuple = (
    *tuple(f"design_sw_long{i}" for i in range(1, 11)),      # Longhouse (93)
    *tuple(f"design_sw_malay{i}" for i in range(1, 6)),      # Mosque & Malay (98)
    *tuple(f"design_sw_chinese{i}" for i in range(1, 6)),    # Chinese (96)
    *tuple(f"design_sw_colonial{i}" for i in range(1, 3)),   # Colonial (41)
    *tuple(f"design_sw_church{i}" for i in range(1, 4)),     # Church additions (59)
    *tuple(f"design_sw_modern{i}" for i in range(1, 3)),     # Modern (32)
    "design_aframe",                                         # A-Frame & Framing
)
# the files whose code draws the Sarawak tiles (ui/designs_panel.py redraws them when one changes)
FILES = ("design_sarawak.py", "design_sw_geo.py") + tuple(g.replace(".", "/") + ".py" for g in GROUPS)


def lathe(profile, n: int = 32):
    """(V, F): the closed solid made by turning *profile* about the upright (z) axis. *profile* is a closed loop of
    (r, z) points (r >= 0) in either direction; its edges on the axis (r = 0 at both ends) are left out, and its
    points on the axis become single poles. Faces outwards."""
    P = np.asarray(profile, float)
    a = np.linspace(0.0, 2.0 * math.pi, int(n), endpoint=False)
    c, s = np.cos(a), np.sin(a)
    V, index = [], []
    for r, z in P:
        if r <= 1e-12:  # a pole
            index.append(np.full(len(a), len(V)))
            V.append((0.0, 0.0, z))
        else:
            index.append(len(V) + np.arange(len(a)))
            V.extend(zip(r * c, r * s, np.full(len(a), z)))
    F = []
    k = len(P)
    for i in range(k):
        p, q = index[i], index[(i + 1) % k]
        if P[i][0] <= 1e-12 and P[(i + 1) % k][0] <= 1e-12:
            continue  # an edge on the axis
        for j in range(len(a)):
            j1 = (j + 1) % len(a)
            for tri in ((p[j], p[j1], q[j1]), (p[j], q[j1], q[j])):
                if len(set(tri)) == 3:
                    F.append(tri)
    V, F = np.asarray(V, float), np.asarray(F, np.int64)
    t = V[F]
    if np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() < 0:
        F = F[:, ::-1]  # the profile went the other way round
    return V, F


def register(designs, builders, round_=(), outlines=None, doorlike=(), on_ridge=(), words=None):
    """Put *designs* (their builders, keyed like designs.BUILDERS) in the design library. *round_*: keys of round
    (or oval) openings; *outlines*: key -> fn(width, height) -> (N, 2) outline of a wall piece's opening from its
    bottom middle; *doorlike*: wall pieces that stand on the floor like a door; *on_ridge*: pieces that go onto a
    pitched roof's ridge when one is clicked; *words*: colour -> the word its parts are named by."""
    designs = tuple(designs)
    keys = [d.key for d in designs]
    taken = [k for k in keys if k in ds.BY_KEY] + [k for k in set(keys) if keys.count(k) > 1]
    if taken:
        raise ValueError(f"These designs are already in the library: {', '.join(sorted(set(taken)))}.")
    for d in designs:
        if d.category not in ds.CATEGORIES:
            ds.CATEGORIES = ds.CATEGORIES + (d.category,)  # a new kind goes last
    ds.DESIGNS = ds.DESIGNS + designs
    ds.BY_KEY.update({d.key: d for d in designs})
    ds.BUILDERS.update(builders)
    ds.ROUND.update(round_)
    ds.OUTLINES.update(outlines or {})
    ds.DOORLIKE.update(doorlike)
    dc.ON_RIDGE.update(on_ridge)
    ds.COLOUR_WORDS.update(words or {})


ds.COLOUR_WORDS.update(WORDS)
for _group in GROUPS:
    importlib.import_module(f"{__package__}.{_group}")
