"""How far the scan's points are from the model's surfaces (no Qt): for Check against the scan (ui/scan_tools.py).

Each point within reach of a building or model gets its exact distance to the nearest face. Where the faces say which
side is outside (a closed shape, or a ground that faces up) the distance has a sign: plus in front of the surface
(outside, or above the ground), minus behind it. Elsewhere only the size is known."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

MAX_POINTS = 1_000_000  # points checked at most: more are thinned evenly, and the report says so
SHARES = (0.01, 0.02, 0.05, 0.10)  # metres


@dataclass
class Surface:
    name: str
    vertices: np.ndarray
    faces: np.ndarray
    low: float = 0.0  # the height of its foot
    side: int = 0  # 1: the faces point outwards, -1: inwards, 0: they don't say


@dataclass
class Check:
    points: np.ndarray  # (N, 3) the points compared
    distance: np.ndarray  # (N,) signed where `signed`, else its size
    signed: np.ndarray  # (N,) bool
    owner: np.ndarray  # (N,) which of `names`
    names: list
    scan: np.ndarray  # (N,) which of the scans given
    index: np.ndarray  # (N,) the point's number in that scan
    step: int = 1  # only every step-th point near the model was checked
    reach: float = 0.5
    skip_low: float = 0.0
    figures: dict = field(default_factory=dict)


def _weld(V, F) -> tuple:
    V = np.asarray(V, float).reshape(-1, 3)
    F = np.asarray(F, np.int64).reshape(-1, 3)
    _u, first, inv = np.unique(np.round(V / 1e-6).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    F = inv.reshape(-1)[F]
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    return V[first], F


def side_of(V, F, ground: bool = False) -> int:
    """Whether the faces of a (welded) mesh all point the same way: 1 outwards (a ground: up), -1 the other way, 0
    they don't say (open, or turned every way)."""
    if not len(F):
        return 0
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    n = int(F.max()) + 1
    there, back = e[:, 0] * n + e[:, 1], e[:, 1] * n + e[:, 0]
    keys, times = np.unique(there, return_counts=True)
    if ground:
        a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        up = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        return 1 if (up >= -1e-12).all() else -1 if (up <= 1e-12).all() else 0
    if (times > 1).any() or not np.isin(back, keys).all():  # a gap, or two faces that disagree
        return 0
    m = V.mean(axis=0)
    vol = np.einsum("ij,ij->i", V[F[:, 0]] - m, np.cross(V[F[:, 1]] - m, V[F[:, 2]] - m)).sum()
    return 1 if vol > 0 else -1 if vol < 0 else 0


def surface(name, V, F, ground: bool = False) -> Surface | None:
    V, F = _weld(V, F)
    if not len(F):
        return None
    return Surface(str(name), V, F, float(V[F, 2].min()), side_of(V, F, ground))


def surfaces_of(prj, bids, mids) -> list:
    """The surfaces of buildings *bids* (a roof piece counts with its building) and models *mids*."""
    from .solid_ops import mesh_of_building, mesh_of_model

    out = []
    for bid in bids:
        b = prj.building(bid)
        if b is None:
            continue
        roof = None if getattr(b, "roof", None) is None else b.roof.solid
        V, F, *_ = mesh_of_building(b)
        out.append(surface(b.name or f"Building {b.id}", V, F))
        if roof is not None:
            V, F, *_ = roof.triangles()
            s = surface(b.name or f"Building {b.id}", V, F)
            if s is not None and out[-1] is not None:
                s.low = out[-1].low
            out.append(s)
    for mid in mids:
        m = prj.model(mid)
        if m is None:
            continue
        V, F, *_ = mesh_of_model(m)
        source = str(getattr(m, "source", ""))
        out.append(surface(m.name, V, F, ground=source.startswith("sandbox:") or source == "auto:terrain"))
    return [s for s in out if s is not None]


def distances(s: Surface, points) -> np.ndarray:
    """The exact distance of each point to *s*, with its sign when the surface has sides."""
    import pyvista as pv
    from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
    from vtkmodules.vtkCommonCore import vtkDoubleArray
    from vtkmodules.vtkFiltersCore import vtkImplicitPolyDataDistance

    P = np.ascontiguousarray(np.asarray(points, float).reshape(-1, 3))
    mid = s.vertices.mean(axis=0)  # near 0: every digit counts
    mesh = pv.PolyData(s.vertices - mid, np.column_stack([np.full(len(s.faces), 3), s.faces]).ravel())
    f = vtkImplicitPolyDataDistance()
    f.SetInput(mesh)
    out = vtkDoubleArray()
    f.FunctionValue(numpy_to_vtk(P - mid, deep=True), out)
    d = vtk_to_numpy(out).astype(float).copy()
    return d * s.side if s.side else np.abs(d)


def check(surfaces, pickers, reach: float = 0.5, skip_low: float = 0.2, max_points: int = MAX_POINTS,
          keep=None) -> Check:
    """Compare the points of *pickers* (scan_pick.PointPicker, one for each scan) within *reach* metres of *surfaces*.
    Points lower than *skip_low* metres above a thing's foot are left out (the ground round it); 0 keeps them."""
    if not surfaces:
        raise ValueError("There is nothing to check: select a building or model, or draw one first.")
    if not reach > 0:
        raise ValueError("The reach must be more than 0.")
    near = []  # (surface, scan, point numbers)
    for i, s in enumerate(surfaces):
        lo, hi = s.vertices[np.unique(s.faces)].min(axis=0) - reach, s.vertices[np.unique(s.faces)].max(axis=0) + reach
        if skip_low > 0:
            lo[2] = max(lo[2], s.low + skip_low)
        if lo[2] > hi[2]:
            continue
        for j, picker in enumerate(pickers):
            idx = picker.in_box(lo, hi)
            if keep is not None and len(idx):
                idx = idx[keep(picker.points[idx])]
            if len(idx):
                near.append((i, j, idx))
    total = sum(len(r[2]) for r in near)
    step = max(1, int(np.ceil(total / max_points)))
    rows = []
    for i, j, idx in near:
        idx = idx[::step]
        d = distances(surfaces[i], pickers[j].points[idx])
        ok = np.abs(d) <= reach
        rows.append((np.full(ok.sum(), i), np.full(ok.sum(), j), idx[ok], d[ok]))
    names = list(dict.fromkeys(s.name for s in surfaces))
    if not sum(len(r[2]) for r in rows):
        return Check(np.zeros((0, 3)), np.zeros(0), np.zeros(0, bool), np.zeros(0, int), names, np.zeros(0, int),
                     np.zeros(0, np.int64), step, reach, skip_low)
    own, scan, idx, d = (np.concatenate(c) for c in zip(*rows))
    order = np.lexsort((np.abs(d), idx, scan))  # a point near two things belongs to the nearer one
    first = np.ones(len(order), bool)
    first[1:] = (idx[order][1:] != idx[order][:-1]) | (scan[order][1:] != scan[order][:-1])
    k = order[first]
    own, scan, idx, d = own[k], scan[k], idx[k], d[k]
    P = np.empty((len(k), 3))
    for j, picker in enumerate(pickers):
        P[scan == j] = picker.points[idx[scan == j]]
    side = np.array([s.side != 0 for s in surfaces])
    who = np.array([names.index(s.name) for s in surfaces])
    c = Check(P, d, side[own], who[own], names, scan, idx, step, float(reach), float(skip_low))
    c.figures = figures(c.distance, c.signed)
    return c


def figures(distance, signed) -> dict:
    """The numbers of the report, in metres and shares from 0 to 1."""
    d, signed = np.asarray(distance, float), np.asarray(signed, bool)
    if not len(d):
        return {"points": 0}
    a = np.abs(d)
    out = {"points": len(d), "with a side": int(signed.sum()), "mean size": float(a.mean()),
           "median size": float(np.median(a)), "95 % within": float(np.percentile(a, 95)),
           "rms": float(np.sqrt((a * a).mean())), "largest": float(a.max()),
           "shares": {s: float((a <= s + 1e-9).mean()) for s in SHARES}}
    if signed.any():
        out["mean"], out["median"] = float(d[signed].mean()), float(np.median(d[signed]))
        out["spread"] = float(d[signed].std())
    return out


def _mm(v) -> str:
    return f"{v * 1000:,.1f} mm"


def report(c: Check, title: str = "", scans=()) -> str:
    """The figures as plain text."""
    f = c.figures
    out = ["Model checked against the scan" + (f": {title}" if title else ""), ""]
    if scans:
        out.append(f"Scan: {', '.join(scans)}")
    out.append(f"Compared: {', '.join(c.names[:8])}" + (f" and {len(c.names) - 8} more" if len(c.names) > 8 else ""))
    out.append(f"Points within {c.reach:g} m of the surfaces" +
               (f", not lower than {c.skip_low:g} m above the foot of each thing" if c.skip_low > 0 else ""))
    if not f.get("points"):
        return "\n".join([*out, "", "No scan points are that close to the model."])
    out.append(f"Points compared: {f['points']:,}" +
               (f" (a sample: one in {c.step} of those near the model)" if c.step > 1 else " (all of them)"))
    out.append("")
    if "mean" in f:
        out += [f"Mean (+ in front of the surface, - behind it): {f['mean'] * 1000:+,.1f} mm",
                f"Median: {f['median'] * 1000:+,.1f} mm", f"Standard deviation: {_mm(f['spread'])}"]
        if f["with a side"] < f["points"]:
            out.append(f"  (from the {f['with a side']:,} points at surfaces that have a front and a back)")
    else:
        out.append("These surfaces don't say which side is the front, so only sizes are given.")
    out += [f"Mean size: {_mm(f['mean size'])}", f"Median size: {_mm(f['median size'])}",
            f"95 % of the points are within: {_mm(f['95 % within'])}", f"RMS: {_mm(f['rms'])}",
            f"Largest: {_mm(f['largest'])}", ""]
    out += [f"Within {s * 100:g} cm: {v * 100:.1f} %" for s, v in f["shares"].items()]
    if len(c.names) > 1:
        out += ["", "Each thing: points, mean size, 95 % within"]
        for i, name in enumerate(c.names):
            a = np.abs(c.distance[c.owner == i])
            out.append(f"  {name}: " + (f"{len(a):,}, {_mm(a.mean())}, {_mm(np.percentile(a, 95))}" if len(a) else
                                         "no points near it"))
    return "\n".join(out)


def save_csv(c: Check, path, offset=(0.0, 0.0, 0.0)) -> int:
    """One row for each point: E, N, height (the design's real coordinates), distance in metres, + / - known, thing."""
    import csv

    P = c.points + np.asarray(offset, float)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["E", "N", "Height", "Distance (m)", "Side known", "Building or model"])
        for (x, y, z), d, s, o in zip(P.tolist(), c.distance.tolist(), c.signed.tolist(), c.owner.tolist()):
            w.writerow([f"{x:.3f}", f"{y:.3f}", f"{z:.3f}", f"{d:.4f}", "yes" if s else "no", c.names[o]])
    return len(P)
