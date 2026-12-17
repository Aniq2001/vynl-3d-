"""What Entity Info says about the selected things besides their names (no Qt; ui/panel_extras.py shows it): volume,
solid or not and why not, surface, material names, and the length of lines.

The numbers are those of Generate Report (model_report.py). A thing is solid when its surface has no gap: every edge
belongs to two faces that run it opposite ways. Nothing here changes the project.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import lines3d, materials, model_report as mr
from .face_make import face_of

QUICK = 3_000  # triangles: up to this many are measured at once, more on a helper thread
MOST = 3_000_000  # ... and more than this only when asked for
MANY = 4_000  # things selected: more than this only when asked for


@dataclass
class Facts:
    volume: float | None = None  # cubic metres; None: not a closed shape, or only lines
    solid: bool | None = None  # None: nothing here could be a solid (lines, one flat face)
    why: str = ""  # why it is no solid, in words
    surface: float | None = None  # square metres; None: only lines
    materials: list = field(default_factory=list)  # names, the one with most surface first
    length: float | None = None  # metres of free lines
    lines: int = 0  # runs of free lines
    flat: bool = False  # one flat free face: its area is the surface, one side


def weight(prj, bids, mids) -> int:
    """About how many triangles have to be looked at."""
    bids, mids = set(bids), set(mids)
    n = sum(m.triangles for m in prj.models if m.id in mids)
    for b in prj.buildings:
        if b.id in bids:
            n += 4 * len(b.polygon.exterior.coords) if b.solid is None else 4 * len(b.solid.faces)
            n += 0 if getattr(b, "roof", None) is None else 4 * len(b.roof.solid.faces)
    return n


def open_reasons(V, F) -> str:
    """Why the surface (V, F) is no solid, in words; "" when nothing is wrong with it."""
    from .solid_ops import _welded

    V, F = _welded(V, F)
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    if not len(F):
        return "there is no surface"
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    way = np.where(e[:, 0] < e[:, 1], 1, -1)
    _u, inv = np.unique(np.sort(e, axis=1), axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    used, turned = np.bincount(inv), np.bincount(inv, weights=way)
    gaps, many = int((used == 1).sum()), int(((used > 2) & (turned != 0)).sum())
    against = int(((used == 2) & (turned != 0)).sum())
    bits = [f"{gaps:,} open edge{'s' * (gaps != 1)}" if gaps else "",
            f"{many:,} edge{'s' * (many != 1)} with more than two faces" if many else "",
            f"faces turned round along {against:,} edge{'s' * (against != 1)}" if against else ""]
    return ", ".join(b for b in bits if b)


def _building_why(b) -> str:
    for s, what in zip(mr._shells(b), ("the walls", "the roof")):
        V, F, _faces = s.triangles()
        if not len(F) or not (s.is_closed() or mr.mesh_closed(V, F)):
            return f"{what}: {open_reasons(V, np.asarray(F, np.int64)) or 'not closed'}"
    return ""


def _names(prj, measured) -> list:
    """Material names of what was measured, with most surface first; colours have the name the design gives them."""
    area: dict[str, float] = {}
    for it in measured:
        for label, e in it.materials.items():
            area[label] = area.get(label, 0.0) + e["surface"]
    kept = {}
    for t in materials.kept_of(prj):
        look = materials.look_of(t.image)
        if look[0] == "#" and str(t.name or "").strip():
            kept.setdefault(f"Colour {look}".upper(), str(t.name).strip())
    out = []
    for label, _a in sorted(area.items(), key=lambda kv: -kv[1]):
        name = kept.get(label.upper(), label)
        if name not in out:
            out.append(name)
    return out


def facts_of(prj, bids, mids) -> Facts:
    """The numbers of these buildings and models together."""
    mids = set(mids)
    runs = [r for m in prj.models if m.id in mids and lines3d.is_lines(m) for r in lines3d.runs_of(m)]
    out = Facts()
    if runs:
        out.lines, out.length = len(runs), float(sum(lines3d.run_length(p, closed) for p, closed in runs))
    measured = mr.measure_items(prj, bids, mids)
    if not measured:
        return out
    if len(measured) == 1 and measured[0].kind == "model":
        m = prj.model(measured[0].id)
        out.flat = face_of(m) is not None
    out.surface = float(sum(i.surface for i in measured))
    out.materials = _names(prj, measured)
    if out.flat:
        return out
    broken = [i for i in measured if not i.closed]
    out.solid = not broken
    if not broken:
        out.volume = float(sum(i.volume or 0.0 for i in measured))
    elif len(measured) == 1:
        i = broken[0]
        out.why = (_building_why(prj.building(i.id)) if i.kind == "building"
                   else open_reasons(*prj.model(i.id).world_mesh())) or "its surface has gaps"
    else:
        names = list(dict.fromkeys(i.name for i in broken))
        out.why = f"{len(broken):,} of {len(measured):,} are not closed: " + ", ".join(names[:3]) + \
                  (" ..." if len(names) > 3 else "")
    return out
