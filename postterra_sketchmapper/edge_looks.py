"""How the design's edges are drawn: thicker, with a bold outline, running past the corners, sketched by hand, with
marked ends and in colours by tag, material or direction. No Qt here.

The edges come in as short straight pieces (P, Q) with a colour each and go out as lines to draw; everything is numpy,
so a few thousand buildings take a moment. The strokes of a sketched line depend only on where the line is: they do not
dance when something else is changed.
"""
from __future__ import annotations

import math
import re

import numpy as np

from . import depth_order

COLOURS = (("plain", "One colour"), ("tag", "By tag"), ("material", "By material"), ("axis", "By direction"))
AXIS = np.array([[214, 48, 49], [39, 154, 79], [45, 98, 220]], np.uint8)  # along the red, the green, the blue axis
PLAIN = {"thick": 1.0, "outline": 0.0, "extend": 0.0, "sketchy": 0, "ends": 0.0, "colour": "plain", "front": None,
         "back": None}
LIMITS = {"thick": (0.25, 10.0), "outline": (0.0, 20.0), "extend": (0.0, 5.0), "sketchy": (0, 10), "ends": (0.0, 10.0)}
HELP = {"thick": "times as thick as usual", "outline": "pixels added to the outer edges", "extend": "metres past the "
        "corners", "sketchy": "0 to 10", "ends": "pixels added at the ends of the lines"}
MAX_EDGES = 300_000  # more than this are drawn the usual way
MAX_OUTLINE = 2_000_000  # triangles whose outer edges are looked for as the view turns
BEND = 5  # points along a sketched stroke


def clean_edges(raw) -> dict:
    """All the keys of PLAIN, each in its range."""
    raw = raw if isinstance(raw, dict) else {}
    out = dict(PLAIN)
    for key, (lo, hi) in LIMITS.items():
        try:
            v = float(raw.get(key, PLAIN[key]))
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(v):
            v = min(hi, max(lo, v))
            out[key] = int(round(v)) if key == "sketchy" else round(v, 3)
    if raw.get("colour") in dict(COLOURS):
        out["colour"] = raw["colour"]
    for key in ("front", "back"):
        if isinstance(raw.get(key), str) and re.fullmatch("#[0-9a-fA-F]{6}", raw[key]):
            out[key] = raw[key].lower()
    return out


def lines_changed(look) -> bool:
    """Whether the lines (not only the faces) look different from the usual."""
    return any(look[k] != PLAIN[k] for k in PLAIN if k not in ("front", "back"))


def rgb(hex_colour) -> tuple:
    return tuple(int(hex_colour[i:i + 2], 16) / 255.0 for i in (1, 3, 5))


def pieces(mesh) -> tuple:
    """(P, Q, (n, 3) colours or None) of the straight pieces of a mesh of lines (pv.PolyData)."""
    pts = np.asarray(mesh.points, float)
    cells = mesh.GetLines()
    from vtkmodules.util.numpy_support import vtk_to_numpy

    if not cells.GetNumberOfCells():
        return np.zeros((0, 3)), np.zeros((0, 3)), None
    start, ids = vtk_to_numpy(cells.GetOffsetsArray()), vtk_to_numpy(cells.GetConnectivityArray())
    joint = np.ones(len(ids) - 1, bool)
    joint[start[1:-1] - 1] = False  # from the end of one line to the start of the next there is nothing
    k = np.nonzero(joint)[0]
    a, b = ids[k], ids[k + 1]
    colours = np.asarray(mesh["rgb"])[a][:, :3] if "rgb" in mesh.point_data else None
    return pts[a], pts[b], colours


def by_direction(P, Q, plain, angle: float = 0.0) -> np.ndarray:
    """Colours: red, green or blue for the pieces along the design's axes (turned by *angle* degrees), else *plain*."""
    d = Q - P
    size = np.linalg.norm(d, axis=1)
    d = np.abs(d @ np.array([[math.cos(math.radians(angle)), -math.sin(math.radians(angle)), 0],
                             [math.sin(math.radians(angle)), math.cos(math.radians(angle)), 0], [0, 0, 1.0]]))
    d /= np.maximum(size, 1e-12)[:, None]
    out = np.broadcast_to(np.asarray(plain, np.uint8), (len(P), 3)).copy()
    best = d.argmax(axis=1)
    on = d[np.arange(len(d)), best] > math.cos(math.radians(1.0)) if len(d) else np.zeros(0, bool)
    out[on] = AXIS[best[on]]
    return out


def _chance(P, Q, n: int) -> np.ndarray:
    """(pieces, n) numbers from -1 to 1 that depend only on where a piece is."""
    at = np.round(np.hstack([P, Q]) * 100.0) @ np.array([12.9898, 78.233, 37.719, 4.581, 91.17, 23.43])
    k = np.arange(1, n + 1) * 1.61803398875
    v = np.sin(at[:, None] * 0.0137 + k * 57.31) * 43758.5453
    return (v - np.floor(v)) * 2.0 - 1.0


def stretched(P, Q, metres: float) -> tuple:
    """The pieces made longer at both ends; a short one by no more than a third of its length."""
    d = Q - P
    size = np.linalg.norm(d, axis=1)
    by = np.minimum(metres, size / 3.0) / np.maximum(size, 1e-12)
    return P - d * by[:, None], Q + d * by[:, None]


def sketched(P, Q, colours, strength: int) -> tuple:
    """Two loose strokes for each piece: (points, points in each line, colours of the points)."""
    d = Q - P
    size = np.linalg.norm(d, axis=1)
    unit = d / np.maximum(size, 1e-12)[:, None]
    flat = np.abs(unit[:, 2]) > 0.9
    side = np.cross(unit, np.where(flat[:, None], [1.0, 0, 0], [0, 0, 1.0]))
    side /= np.maximum(np.linalg.norm(side, axis=1), 1e-12)[:, None]
    other = np.cross(unit, side)
    off = strength * np.minimum(0.0025 * size + 0.006, 0.05)  # metres: a long line strays more, up to half a metre
    c = _chance(P, Q, 2 * (4 + 2 * BEND))
    out = []
    t = np.linspace(0.0, 1.0, BEND)
    for s in range(2):
        r = c[:, s * (4 + 2 * BEND):]
        a0, a1 = -0.6 * off * (0.4 + np.abs(r[:, 0])), size + 0.6 * off * (0.4 + np.abs(r[:, 1]))  # past the corners
        along = a0[:, None] + (a1 - a0)[:, None] * t
        bow = np.sin(math.pi * t) * r[:, 2:3] + (r[:, 3:4] * (1 - t) + r[:, 4:5] * t) * 0.5
        bow2 = np.sin(math.pi * t) * r[:, 5:6] + r[:, 6:6 + BEND] * 0.15
        out.append(P[:, None] + unit[:, None] * along[..., None] + side[:, None] * (bow * off[:, None])[..., None]
                   + other[:, None] * (bow2 * off[:, None] * 0.6)[..., None])
    pts = np.concatenate(out).reshape(-1, 3)
    return pts, np.full(2 * len(P), BEND), np.repeat(np.concatenate([colours, colours]), BEND, axis=0)


def strokes(P, Q, colours, look) -> tuple:
    """(points, points in each line, colours of the points) of the pieces in the *look*."""
    colours = np.asarray(colours, np.uint8)
    if look["extend"]:
        P, Q = stretched(P, Q, look["extend"])
    if look["sketchy"]:
        return sketched(P, Q, colours, look["sketchy"])
    pts = np.empty((2 * len(P), 3))
    pts[0::2], pts[1::2] = P, Q
    return pts, np.full(len(P), 2), np.repeat(colours, 2, axis=0)


def ends(P, Q, colours, look) -> tuple:
    """Short pieces at both ends of every line, to be drawn thicker."""
    if look["extend"]:
        P, Q = stretched(P, Q, look["extend"])
    d = Q - P
    size = np.linalg.norm(d, axis=1)
    by = (np.minimum(0.35, size * 0.12) / np.maximum(size, 1e-12))[:, None]
    pts = np.empty((4 * len(P), 3))
    pts[0::4], pts[1::4], pts[2::4], pts[3::4] = P, P + d * by, Q - d * by, Q
    return pts, np.full(2 * len(P), 2), np.repeat(np.asarray(colours, np.uint8), 4, axis=0)


def mesh_of(pts, n, colours):
    import pyvista as pv

    start = np.cumsum(n) - n
    mesh = pv.PolyData(pts, lines=np.insert(np.arange(len(pts)), start, n))
    mesh["rgb"] = np.asarray(colours, np.uint8)
    return mesh


class OuterEdges:
    """The outer edges of the surfaces (V, F) as seen from anywhere: what is slow is done once. *open_edges*: the rims
    of open surfaces count too."""

    def __init__(self, V, F, open_edges=None):
        V, F = np.asarray(V, float).reshape(-1, 3), np.asarray(F, np.int64).reshape(-1, 3)
        self.a = V[F[:, 0]] if len(F) else np.zeros((0, 3))
        self.n = np.cross(V[F[:, 1]] - self.a, V[F[:, 2]] - self.a) if len(F) else np.zeros((0, 3))
        self.P = self.Q = np.zeros((0, 3))
        self.f1 = self.f2 = np.zeros(0, np.int64)
        self.rim = np.zeros(0, bool)
        if not len(F):
            return
        mix = np.array([73856093, 19349663, 83492791], np.int64)  # one number for each place (to a tenth of a mm)
        spot = (np.round((V - V.min(axis=0)) * 1e4).astype(np.int64) * mix).sum(axis=1)
        _u, g = np.unique(spot, return_inverse=True)
        g = g.reshape(-1)
        e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        face = np.tile(np.arange(len(F)), 3)
        lo, hi = np.minimum(g[e[:, 0]], g[e[:, 1]]), np.maximum(g[e[:, 0]], g[e[:, 1]])
        key = lo * (int(g.max()) + 1) + hi
        order = np.argsort(key, kind="stable")
        first = np.nonzero(np.concatenate([[True], np.diff(key[order]) != 0]))[0]
        count = np.diff(np.append(first, len(order)))
        two = first[count == 2]
        one = first[count == 1]
        if open_edges is not None:
            one = one[np.asarray(open_edges, bool)[face[order[one]]]]
        else:
            one = one[:0]
        at = np.concatenate([order[two], order[one]])
        self.f1 = face[at]
        self.f2 = np.concatenate([face[order[two + 1]], face[order[one]]])
        self.rim = np.concatenate([np.zeros(len(two), bool), np.ones(len(one), bool)])
        flat = np.zeros(len(at), bool)  # a fold of nothing is never an outer edge
        n = self.n / np.maximum(np.linalg.norm(self.n, axis=1), 1e-30)[:, None]
        flat[:len(two)] = np.einsum("ij,ij->i", n[self.f1[:len(two)]], n[self.f2[:len(two)]]) > 1 - 1e-12
        keep = ~flat
        self.P, self.Q = V[e[at[keep], 0]], V[e[at[keep], 1]]
        self.f1, self.f2, self.rim = self.f1[keep], self.f2[keep], self.rim[keep]
        self.points = np.empty((2 * len(self.P), 3))
        self.points[0::2], self.points[1::2] = self.P, self.Q

    def seen_from(self, eye, parallel: bool = False) -> np.ndarray:
        """Which of the edges (P, Q) are outer edges. *eye*: the eye's place, or the direction to it."""
        if not len(self.P):
            return np.zeros(0, bool)
        to = np.asarray(eye, float) - (0.0 if parallel else self.a)
        front = np.einsum("ij,ij->i", self.n, np.broadcast_to(to, self.n.shape)) > 0
        return (front[self.f1] != front[self.f2]) | self.rim


class OutlineActor:
    """The outer edges as thick lines, right for each view's camera just before that view is drawn."""

    def __init__(self, edges: OuterEdges, colour, width: float):
        from vtkmodules.util.numpy_support import numpy_to_vtk
        from vtkmodules.vtkCommonCore import vtkPoints
        from vtkmodules.vtkCommonDataModel import vtkPolyData
        from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper

        self.edges = edges
        self.data = vtkPolyData()
        if len(edges.P):
            pts = vtkPoints()
            pts.SetData(numpy_to_vtk(edges.points, deep=True))
            self.data.SetPoints(pts)
        mapper = vtkPolyDataMapper()
        mapper.SetInputData(self.data)
        mapper.SetResolveCoincidentTopologyToPolygonOffset()
        self.actor = vtkActor()
        self.actor.SetMapper(mapper)
        depth_order.line_on_face(self.actor)
        p = self.actor.GetProperty()
        p.SetLighting(False)
        p.SetColor(*colour)
        p.SetLineWidth(width)
        p.SetRenderLinesAsTubes(False)
        self.actor.PickableOff()
        self._key = None
        self.place_for(None)

    def place(self, renderer) -> None:
        cam = renderer.GetActiveCamera()
        flat = bool(cam.GetParallelProjection())
        self.place_for(tuple(-c for c in cam.GetDirectionOfProjection()) if flat else cam.GetPosition(), flat)

    def place_for(self, eye, flat=False) -> None:
        from vtkmodules.util.numpy_support import numpy_to_vtkIdTypeArray
        from vtkmodules.vtkCommonDataModel import vtkCellArray

        if eye is None or (key := (tuple(eye), flat)) == self._key:
            return
        self._key = key
        k = np.nonzero(self.edges.seen_from(eye, flat))[0].astype(np.int64)
        cells = vtkCellArray()
        ids = np.empty(2 * len(k), np.int64)
        ids[0::2], ids[1::2] = 2 * k, 2 * k + 1
        cells.SetData(numpy_to_vtkIdTypeArray(np.arange(0, 2 * len(k) + 1, 2, dtype=np.int64), deep=True),
                      numpy_to_vtkIdTypeArray(ids, deep=True))
        self.data.SetLines(cells)
        self.data.Modified()
