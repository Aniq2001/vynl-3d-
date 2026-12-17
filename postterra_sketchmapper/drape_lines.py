"""Lines and outlines dropped straight down onto a terrain (no Qt; the window part is ui/shape_tools.py).

``draped`` gives the line on the terrain's surface, with a corner wherever it crosses an edge of the terrain.
``cut_parts`` cuts the terrain's triangles along closed outlines: what is inside becomes a part of its own, so that it
can be painted alone, and the surface stays as it was."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import shapely
from shapely.geometry import Polygon

from . import lines3d as ln
from .compact import weld

JUMP = 1e-4  # m: the surface is stepped where it changes by more than this at one point
MOST_POINTS = 200_000


class Ground:
    """A terrain's triangles, ready to be asked what lies over a line in plan."""

    def __init__(self, V, F):
        T = np.asarray(V, float)[np.asarray(F, np.int64).reshape(-1, 3)]
        a, b, c = T[:, 0, :2], T[:, 1, :2], T[:, 2, :2]
        area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        T, area = T[np.abs(area) > 1e-12], area[np.abs(area) > 1e-12]  # (upright ones have no height of their own)
        if not len(T):
            raise ValueError("The terrain has no surface to drop lines onto.")
        T[area < 0] = T[area < 0][:, ::-1]
        self.T = T
        self.lo, self.hi = T[:, :, :2].min(axis=1), T[:, :, :2].max(axis=1)
        self.tree = shapely.STRtree(shapely.box(*self.lo.T, *self.hi.T))

    def along(self, a, b) -> list:
        """The surface under (or over) the plan segment a-b: [(t0, t1, z0, z1)] with t from 0 to 1, the topmost
        surface, in order, with gaps where there is no terrain."""
        a, b = np.asarray(a, float)[:2], np.asarray(b, float)[:2]
        d = b - a
        T = self.T[self.tree.query(shapely.LineString([a, b]))]
        if not len(T):
            return []
        t0, t1 = np.zeros(len(T)), np.ones(len(T))
        for k in range(3):  # cut the segment by the three sides
            p, q = T[:, k, :2], T[:, (k + 1) % 3, :2]
            e = q - p
            at = e[:, 0] * (a[1] - p[:, 1]) - e[:, 1] * (a[0] - p[:, 0])  # how far inside the start is
            way = e[:, 0] * d[1] - e[:, 1] * d[0]
            with np.errstate(divide="ignore", invalid="ignore"):
                t = -at / way
            flat = np.abs(way) < 1e-14
            t1 = np.where(flat & (at < -1e-12 * np.abs(e).max(axis=1)), -1.0, t1)
            t0 = np.where(~flat & (way > 0), np.maximum(t0, t), t0)
            t1 = np.where(~flat & (way < 0), np.minimum(t1, t), t1)
        on = t1 - t0 > 1e-9
        T, t0, t1 = T[on], t0[on], t1[on]
        if not len(T):
            return []
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])

        def z(t):  # the height of every triangle's plane at t
            x = a + d * t
            return T[:, 0, 2] - ((x - T[:, 0, :2]) * n[:, :2]).sum(axis=1) / n[:, 2]

        out = []
        stops = np.unique(np.concatenate([t0, t1]))
        stops = stops[np.concatenate([[True], np.diff(stops) > 1e-9])]
        for lo, hi in zip(stops, stops[1:]):
            mid = (lo + hi) / 2
            here = np.flatnonzero((t0 <= mid) & (mid <= t1))
            if not len(here):
                continue
            k = here[int(np.argmax(z(mid)[here]))]
            out.append((float(lo), float(hi), float(z(lo)[k]), float(z(hi)[k])))
        return out


def draped(ground: Ground, points, closed: bool = False) -> list:
    """The line dropped onto the terrain: [(points, closed)]; several where it leaves the terrain in between."""
    P = np.asarray(points, float)
    Q = np.vstack([P, P[:1]]) if closed else P
    runs, now = [], []
    for a, b in zip(Q, Q[1:]):
        if np.linalg.norm((b - a)[:2]) < 1e-9:
            continue  # straight up: one point in plan
        end = 0.0
        for t0, t1, z0, z1 in ground.along(a, b):
            p, q = [*(a + (b - a) * t0)[:2], z0], [*(a + (b - a) * t1)[:2], z1]
            if now and t0 - end > 1e-6:
                runs.append(now)
                now = []
            if not now:
                now = [p]
            elif abs(now[-1][2] - z0) > JUMP:
                now.append(p)  # a step in the surface
            now.append(q)
            end = t1
        if now and end < 1 - 1e-6:
            runs.append(now)
            now = []
    if now:
        runs.append(now)
    runs = [_tidy(np.array(r)) for r in runs if len(r) > 1]
    if closed and runs and np.linalg.norm(runs[0][0] - runs[-1][-1]) < 1e-6:
        if len(runs) == 1:
            return [(runs[0][:-1], True)]
        runs[0] = np.vstack([runs.pop()[:-1], runs[0]])
    return [(r, False) for r in runs]


def _tidy(P) -> np.ndarray:
    """Without points twice or in the middle of a straight piece."""
    P = P[np.concatenate([[True], np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-7])]
    if len(P) < 3:
        return P
    a, b = P[1:-1] - P[:-2], P[2:] - P[1:-1]
    bend = np.linalg.norm(np.cross(a, b), axis=1) > 1e-7 * np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return P[np.concatenate([[True], bend, [True]])]


def outlines_of(prj, bids, mids) -> tuple:
    """(runs, closed outlines in plan) of lines, faces, models and buildings."""
    from .face_make import face_of

    runs, areas = [], []

    def ring(poly, z):
        areas.append(poly)
        for r in (poly.exterior, *poly.interiors):
            xy = np.asarray(r.coords)[:-1, :2]
            runs.append((np.column_stack([xy, np.full(len(xy), z)]), True))

    for i in bids:
        b = prj.building(i)
        for poly in getattr(b.polygon, "geoms", [b.polygon]):
            ring(poly, b.base_z)
    for i in mids:
        m = prj.model(i)
        if ln.is_lines(m):
            for P, closed in ln.runs_of(m):
                runs.append((P, closed))
                if closed and len(P) > 2:
                    poly = Polygon(P[:, :2])
                    areas.append(poly if poly.is_valid else poly.buffer(0))
            continue
        got = face_of(m)
        if got is not None and abs(got[0].n[2]) > 0.05:
            plane, poly = got
            flat = Polygon(plane.world(poly.exterior.coords)[:, :2],
                           [plane.world(r.coords)[:, :2] for r in poly.interiors])
            ring(flat, float(plane.origin[2]))
            continue
        V, F = m.world_mesh()
        tri = shapely.polygons(V[F][:, :, :2])
        shade = shapely.union_all(shapely.buffer(tri[shapely.area(tri) > 1e-10], 0))
        for poly in shapely.get_parts(shade):
            if poly.geom_type == "Polygon" and poly.area > 1e-6:
                ring(poly, float(V[:, 2].min()))
    return runs, [p for p in areas if not p.is_empty and p.area > 1e-8]


def drape(prj, terrain: int, bids, mids, extra=()) -> dict:
    """The lines and outlines of the things (and the runs *extra*) as free lines on model *terrain*. One undo step.
    {"lines": [model ids], "length": m, "missed": how many lines lie beside the terrain}."""
    m = prj.model(int(terrain))
    ground = Ground(*m.world_mesh())
    runs = [*outlines_of(prj, bids, mids)[0], *extra]
    if not runs:
        raise ValueError("Select the lines, faces or buildings to drop onto the terrain as well.")
    out, missed = [], 0
    for P, closed in runs:
        got = draped(ground, P, closed)
        missed += not got
        out += got
    if not out:
        raise ValueError("None of them is over the terrain.")
    if sum(len(P) for P, _c in out) > MOST_POINTS:
        raise ValueError("That would be too many points: drop fewer lines at once.")
    prj.checkpoint()
    made = ln.add_lines(prj, out, name="Lines on the terrain")
    long = sum(float(np.linalg.norm(np.diff(np.vstack([P, P[:1]]) if c else P, axis=0), axis=1).sum()) for P, c in out)
    return {"lines": [made.id], "length": long, "missed": missed}


# ---------------------------------------------------------------------------------------------- cutting the terrain
def _cut(T, UV, area) -> tuple:
    """Triangles (with texture corners) cut by the plan shape *area*: (inside T, UV, outside T, UV)."""
    shapely.prepare(area)
    tri = shapely.polygons(T[:, :, :2])
    flat = shapely.area(tri) < 1e-12
    mid = T.mean(axis=1)
    inside = shapely.covers(area, tri)
    inside[flat] = shapely.contains_xy(area, mid[flat, 0], mid[flat, 1])
    across = shapely.intersects(area.boundary, tri) & ~flat & ~inside
    rows = {True: ([T[inside]], [UV[inside]]), False: ([T[~inside & ~across]], [UV[~inside & ~across]])}
    for k in np.flatnonzero(across):
        t, uv, g = T[k], UV[k], tri[k]
        x = np.column_stack([t[1, :2] - t[0, :2], t[2, :2] - t[0, :2]])
        back = np.linalg.inv(x)
        up = np.linalg.det(x) > 0
        for side, piece in ((True, g.intersection(area)), (False, g.difference(area))):
            for p in shapely.get_parts(piece):
                if p.geom_type != "Polygon" or p.area < 1e-10:
                    continue
                got = _flat_triangles(p)
                q = got.reshape(-1, 2) - t[0, :2]
                b = q @ back.T
                w = np.column_stack([1 - b.sum(axis=1), b])
                P = np.column_stack([got.reshape(-1, 2), w @ t[:, 2]]).reshape(-1, 3, 3)
                U = (w @ uv).reshape(-1, 3, 2)
                e, f = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
                wrong = (e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0] > 0) != up
                P[wrong], U[wrong] = P[wrong][:, ::-1], U[wrong][:, ::-1]
                rows[side][0].append(P)
                rows[side][1].append(U)
    return tuple(np.concatenate(x) for x in (*rows[True], *rows[False]))


def _flat_triangles(p) -> np.ndarray:
    from .outlines import triangulate_polygon

    return np.asarray(triangulate_polygon(p), float).reshape(-1, 3, 2)


def cut_parts(parts, area) -> tuple:
    """The terrain's parts (in the world) cut along the plan shape *area*: (the parts, the inside ones last; how many
    there are inside)."""
    out, ins = [], []
    for p in parts:
        T = np.asarray(p.vertices, float)[np.asarray(p.faces, np.int64)]
        UV = np.zeros((len(T), 3, 2)) if p.uv is None else np.asarray(p.uv, float)[np.asarray(p.faces, np.int64)]
        a, ua, b, ub = _cut(T, UV, area)
        for P, U, rows, name in ((b, ub, out, p.name), (a, ua, ins, "Inside")):
            if len(P):
                V, F, uv = weld(np.round(P.reshape(-1, 3), 7), np.arange(3 * len(P)).reshape(-1, 3),
                                None if p.uv is None else U.reshape(-1, 2))
                if len(F):
                    rows.append(replace(p, vertices=V, faces=F, uv=uv, name=name))
    return out + ins, len(ins)


def cut_terrain(prj, terrain: int, bids, mids, extra=(), unique: bool = True) -> dict:
    """Terrain model *terrain* cut along the closed outlines of the things; each part inside can be painted alone.
    One undo step. {"parts": inside parts, "area": m2 in plan}."""
    from .solid_ops import _OneStep, _set_model_parts, _unique_for

    m = ln._need_free(prj, [terrain])[0]
    areas = outlines_of(prj, bids, mids)[1]
    areas += [Polygon(np.asarray(P)[:, :2]).buffer(0) for P, closed in extra if closed and len(P) > 2]
    if not areas:
        raise ValueError("Select a closed line, a face or a building over the terrain as well: the terrain is cut "
                         "along its outline.")
    area = shapely.union_all(areas)
    world = [replace(p, vertices=m._to_world(p.vertices)) for p in m.parts if len(p.faces)]
    parts, n = cut_parts(world, area)
    if not n:
        raise ValueError("The outline is not over the terrain.")
    if n == len(parts):
        raise ValueError("The whole terrain is inside that outline: there is nothing to cut.")
    with _OneStep(prj):
        if unique:
            _unique_for(prj, (), [m.id])
        _set_model_parts(prj, prj.model(m.id), parts)
    return {"parts": n, "area": float(area.area)}
