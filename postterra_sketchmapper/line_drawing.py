"""The view as a drawing of lines without the hidden ones: an SVG or a PDF that can be made any size. No Qt here.

The edges are the design's own (and the outer edge of rounded things, as seen from the eye). Which parts of them are in
sight is read from a picture of depths drawn off the screen: each edge is looked at every pixel or so, and a part is
hidden where something stands clearly in front of it.
"""
from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

MAX_EDGES = 200_000
DEPTHS = 2400  # pixels along the longer side of the depth picture


class DrawingError(ValueError):
    """The drawing cannot be made; the text says why."""


def outer_edges(V, F, eye, parallel: bool = False) -> tuple:
    """(P, Q) of the edges between a triangle that faces the eye and one that does not: the outline of rounded
    things. *eye*: the eye's place, or in a parallel view the direction to it."""
    V, F = np.asarray(V, float), np.asarray(F, np.int64).reshape(-1, 3)
    if not len(F):
        return np.zeros((0, 3)), np.zeros((0, 3))
    _u, same = np.unique(np.round(V, 5), axis=0, return_inverse=True)
    G = same.reshape(-1)[F]
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = np.cross(B - A, C - A)
    to = np.asarray(eye, float) if parallel else np.asarray(eye, float) - (A + B + C) / 3.0
    front = np.einsum("ij,ij->i", n, np.broadcast_to(to, n.shape)) > 0
    ends = np.concatenate([G[:, [0, 1]], G[:, [1, 2]], G[:, [2, 0]]])
    real = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    face = np.tile(np.arange(len(F)), 3)
    ends.sort(axis=1)
    order = np.lexsort((ends[:, 1], ends[:, 0]))
    e = ends[order]
    start = np.concatenate([[True], np.any(e[1:] != e[:-1], axis=1)])
    first = np.nonzero(start)[0]
    count = np.diff(np.append(first, len(e)))
    two = first[count == 2]
    f1, f2 = face[order[two]], face[order[two + 1]]
    pick = real[order[two[front[f1] != front[f2]]]]
    return V[pick[:, 0]], V[pick[:, 1]]


def _matrix(cam, aspect) -> np.ndarray:
    m = cam.GetCompositeProjectionTransformMatrix(aspect, -1.0, 1.0)
    return np.array([[m.GetElement(i, j) for j in range(4)] for i in range(4)])


def cut_edges(P, Q, planes) -> tuple:
    """The edges without what section planes [(origin, normal)] take away (the side the normal points from)."""
    P, Q = np.asarray(P, float).reshape(-1, 3), np.asarray(Q, float).reshape(-1, 3)
    for o, n in planes:
        a, b = (P - np.asarray(o, float)) @ np.asarray(n, float), (Q - np.asarray(o, float)) @ np.asarray(n, float)
        keep = (a >= -1e-6) | (b >= -1e-6)
        P, Q, a, b = P[keep], Q[keep], a[keep], b[keep]
        t = np.clip(a / np.where(a == b, 1.0, a - b), 0.0, 1.0)[:, None]
        at = P + (Q - P) * t
        P, Q = np.where((a < -1e-6)[:, None], at, P), np.where((b < -1e-6)[:, None], at, Q)
    return P, Q


def visible_lines(P, Q, V, F, camera, size, planes=()) -> np.ndarray:
    """(n, 2, 2) pieces of the edges P -> Q that are in sight past the triangles (V, F), in the pixels of a picture of
    *size* = (width, height), y down. *camera*: a vtkCamera. *planes*: section planes, as for :func:`cut_edges`."""
    import pyvista as pv
    from vtkmodules.vtkCommonDataModel import vtkPlane
    from vtkmodules.vtkRenderingCore import vtkCamera

    from .sun_study import _depth_actor, _depths, _pixels

    P, Q = np.asarray(P, float).reshape(-1, 3), np.asarray(Q, float).reshape(-1, 3)
    P, Q = cut_edges(P, Q, planes)
    none = np.zeros((0, 2, 2))
    if len(P) > MAX_EDGES:
        raise DrawingError(f"The view has {len(P):,} edges, too many for a line drawing (at most {MAX_EDGES:,}). Hide "
                           "some of the design, or save it as a picture.")
    if not len(P):
        return none
    W, H = size
    grow = DEPTHS / max(W, H)
    w, h = max(2, int(round(W * grow))), max(2, int(round(H * grow)))
    cam = vtkCamera()
    cam.DeepCopy(camera)
    far_all = np.vstack([P, Q] + ([np.asarray(V, float)] if len(V) else []))
    eye, look = np.array(cam.GetPosition()), np.array(cam.GetDirectionOfProjection())
    along = (far_all - eye) @ look
    flat = bool(cam.GetParallelProjection())
    far = float(along.max()) * 1.01 + 0.1
    near = float(along.min()) - 0.1 - 0.01 * abs(far) if flat else max(float(along.min()) * 0.9, far * 1e-4, 0.05)
    if far <= near:
        return none
    cam.SetClippingRange(near, far)
    M = _matrix(cam, w / h)
    a, b = (np.column_stack([X, np.ones(len(X))]) @ M.T for X in (P, Q))
    # cut off what is behind the near plane: z >= -w
    da, db = a[:, 2] + a[:, 3], b[:, 2] + b[:, 3]
    keep = (da > 0) | (db > 0)
    a, b, da, db = a[keep], b[keep], da[keep], db[keep]
    t = da / np.where(da == db, 1.0, da - db)
    cut = a + (b - a) * t[:, None]
    a, b = np.where((da <= 0)[:, None], cut, a), np.where((db <= 0)[:, None], cut, b)
    a, b = a / np.maximum(a[:, 3:], 1e-12), b / np.maximum(b[:, 3:], 1e-12)
    # and at the four sides of the picture (Liang-Barsky)
    t0, t1 = np.zeros(len(a)), np.ones(len(a))
    d = b - a
    for k in (0, 1):
        for sign in (-1.0, 1.0):
            p, q = sign * d[:, k], 1.0 - sign * a[:, k]
            with np.errstate(divide="ignore", invalid="ignore"):
                r = q / p
            t1 = np.where(p > 0, np.minimum(t1, r), t1)
            t0 = np.where(p < 0, np.maximum(t0, r), t0)
            t0 = np.where((p == 0) & (q < 0), 2.0, t0)
    keep = t1 > t0
    a, b = (a + d * t0[:, None])[keep], (a + d * t1[:, None])[keep]
    if not len(a):
        return none

    def pixel(c):
        return np.column_stack([(c[:, 0] + 1) / 2 * w, (c[:, 1] + 1) / 2 * h, (c[:, 2] + 1) / 2])

    a, b = pixel(a), pixel(b)
    if len(F):
        plot = pv.Plotter(off_screen=True, window_size=(w, h), lighting="none")
        try:
            plot.render_window.SetMultiSamples(0)
            plot.set_background("white")
            solid = _depth_actor(plot, pv.PolyData.from_regular_faces(np.asarray(V, float), np.asarray(F, np.int64)))
            for o, n_ in planes:
                cut = vtkPlane()
                cut.SetOrigin(*o)
                cut.SetNormal(*n_)
                solid.GetMapper().AddClippingPlane(cut)
            plot.camera.DeepCopy(cam)
            plot.render_window.Render()
            z = _depths(_pixels(plot))
        finally:
            plot.close()
    else:
        z = np.full((h, w), np.inf)
    # a spot is in sight when it is not farther than the farthest thing in the 3 x 3 pixels round it
    for axis in (0, 1):
        x = np.moveaxis(z.copy(), axis, 0)
        y = np.moveaxis(z, axis, 0)
        np.maximum(y[1:], x[:-1], out=y[1:])
        np.maximum(y[:-1], x[1:], out=y[:-1])
    n = np.maximum(2, np.ceil(np.abs(b - a)[:, :2].max(axis=1)).astype(np.int64) + 1)
    n = np.minimum(n, 4 * max(w, h))
    edge = np.repeat(np.arange(len(a)), n)
    k = np.arange(len(edge)) - np.repeat(np.cumsum(n) - n, n)
    t = (k + 0.5) / n[edge]
    s = a[edge] + (b - a)[edge] * t[:, None]
    ix = np.clip(s[:, 0].astype(np.int64), 0, w - 1)
    iy = np.clip(s[:, 1].astype(np.int64), 0, h - 1)

    def metres(depth):  # how far from the eye a depth is
        depth = np.minimum(depth, 1.0)
        return near + depth * (far - near) if flat else near * far / (far - depth * (far - near))

    away = metres(s[:, 2])
    seen = s[:, 2] <= z[iy, ix] + 1e-7
    seen |= away <= metres(z[iy, ix]) + 0.01 + 5e-4 * away
    # runs of spots in sight on one edge become lines; a hidden gap or a sliver of one or two pixels is a rounding
    new = np.concatenate([[True], edge[1:] != edge[:-1]])
    flip = new | np.concatenate([[True], seen[1:] != seen[:-1]])
    first = np.nonzero(flip)[0]
    last = np.append(first[1:], len(edge)) - 1
    run_edge, run_seen, length = edge[first], seen[first].copy(), last - first + 1
    alone = length >= n[run_edge]
    inside = np.concatenate([[False], run_edge[1:] == run_edge[:-1]]) & np.concatenate(
        [run_edge[1:] == run_edge[:-1], [False]])
    run_seen[(length <= max(2, int(np.ceil(1.6 * grow)))) & ~alone & run_seen] = False
    run_seen[(length <= 2) & ~alone & inside & ~seen[first]] = True
    t_from, t_to = k[first] / n[run_edge], (k[last] + 1) / n[run_edge]
    lines = []
    i, total = 0, len(first)
    while i < total:
        if not run_seen[i]:
            i += 1
            continue
        j = i
        while j + 1 < total and run_edge[j + 1] == run_edge[i] and run_seen[j + 1]:
            j += 1
        lines.append((run_edge[i], t_from[i], t_to[j]))
        i = j + 1
    if not lines:
        return none
    e = np.array([x[0] for x in lines], np.int64)
    u0, u1 = np.array([x[1] for x in lines])[:, None], np.array([x[2] for x in lines])[:, None]
    A, B = a[e, :2], b[e, :2]
    out = np.stack([A + (B - A) * u0, A + (B - A) * u1], axis=1) / grow
    out[..., 1] = H - out[..., 1]
    return out


def tidy(lines, tol: float = 0.02) -> np.ndarray:
    """Without the lines that are there twice and those with no length."""
    lines = np.asarray(lines, float).reshape(-1, 2, 2)
    if not len(lines):
        return lines
    lines = lines[np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1) > 0.1]
    turn = (lines[:, 0, 0] > lines[:, 1, 0]) | ((lines[:, 0, 0] == lines[:, 1, 0]) & (lines[:, 0, 1] > lines[:, 1, 1]))
    lines[turn] = lines[turn][:, ::-1]
    _u, at = np.unique(np.round(lines / tol).astype(np.int64).reshape(-1, 4), axis=0, return_index=True)
    return lines[np.sort(at)]


def _rgb(colour) -> tuple:
    c = str(colour or "#1f2328").lstrip("#")
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


def to_svg(lines, size, width_mm: float = 297.0, line_mm: float = 0.25, colour: str = "#1f2328", back=None,
           title: str = "", mark: str = "") -> str:
    """The drawing as SVG text, *width_mm* wide. *mark*: a small text in the lower right corner."""
    W, H = size
    mm = width_mm / W
    path = "".join(f"M{a[0]:.2f} {a[1]:.2f}L{b[0]:.2f} {b[1]:.2f}" for a, b in lines)
    out = ['<?xml version="1.0" encoding="UTF-8"?>',
           f'<svg xmlns="http://www.w3.org/2000/svg" width="{width_mm:.3f}mm" height="{H * mm:.3f}mm" '
           f'viewBox="0 0 {W:g} {H:g}">', f"<title>{escape(title or 'Line drawing')}</title>"]
    if back:
        out.append(f'<rect width="{W:g}" height="{H:g}" fill="{back}"/>')
    out.append(f'<path d="{path}" fill="none" stroke="{colour}" stroke-width="{line_mm / mm:.4f}" '
               'stroke-linecap="round"/>')
    if mark:
        out.append(f'<text x="{W - 4 / mm:.2f}" y="{H - 4 / mm:.2f}" text-anchor="end" font-family="sans-serif" '
                   f'font-size="{3.5 / mm:.2f}" fill="{colour}" fill-opacity="0.6">{escape(mark)}</text>')
    return "\n".join([*out, "</svg>"]) + "\n"


def to_pdf(lines, size, width_mm: float = 297.0, line_mm: float = 0.25, colour: str = "#1f2328", back=None,
           title: str = "", mark: str = "") -> bytes:
    """The drawing as a PDF page of just its size."""
    import zlib

    W, H = size
    pt = width_mm / W * 72 / 25.4
    page = (W * pt, H * pt)
    ink = " ".join(f"{c / 255:.4f}" for c in _rgb(colour))
    body = []
    if back:
        body.append(" ".join(f"{c / 255:.4f}" for c in _rgb(back)) + f" rg 0 0 {page[0]:.3f} {page[1]:.3f} re f")
    body.append(f"{ink} RG {line_mm * 72 / 25.4:.4f} w 1 J")
    xy = np.asarray(lines, float).reshape(-1, 4) * pt
    body += [f"{a:.2f} {page[1] - b:.2f} m {c:.2f} {page[1] - d:.2f} l S" for a, b, c, d in xy]

    def text(s):
        s = s.encode("cp1252", "replace")
        return b"(" + s.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)") + b")"

    stream = "\n".join(body).encode()
    if mark:
        wide = len(mark) * 5.0
        stream += f"\n{ink} rg BT /F1 10 Tf {max(4.0, page[0] - 11 - wide):.2f} 11 Td ".encode() + text(mark) \
            + b" Tj ET"
    packed = zlib.compress(stream)
    things = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
              f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {page[0]:.3f} {page[1]:.3f}] /Contents 4 0 R "
              "/Resources << /Font << /F1 5 0 R >> >> >>".encode(),
              f"<< /Length {len(packed)} /Filter /FlateDecode >>\nstream\n".encode() + packed + b"\nendstream",
              b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
              b"<< /Title " + text(title or "Line drawing") + b" >>"]
    out, at = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n"), []
    for i, thing in enumerate(things, 1):
        at.append(len(out))
        out += f"{i} 0 obj\n".encode() + thing + b"\nendobj\n"
    table = len(out)
    out += f"xref\n0 {len(things) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{p:010d} 00000 n \n".encode() for p in at)
    out += f"trailer\n<< /Size {len(things) + 1} /Root 1 0 R /Info 6 0 R >>\nstartxref\n{table}\n%%EOF\n".encode()
    return bytes(out)


def save(path, lines, size, **look) -> Path:
    from .export_nodes import write_whole

    path = Path(path)
    ext = path.suffix.lower()
    if ext not in (".svg", ".pdf"):
        raise DrawingError("Save the line drawing as .svg or .pdf.")
    if not len(lines):
        raise DrawingError("There are no edges in the view: draw a building or place a model first.")
    data = to_svg(lines, size, **look).encode("utf-8") if ext == ".svg" else to_pdf(lines, size, **look)
    return Path(write_whole(path, data))


class DepthView:
    """How far the nearest thing is in every pixel of a picture taken by *camera*: which spots are in sight."""

    def __init__(self, V, F, camera, size, side: int = DEPTHS):
        import pyvista as pv
        from vtkmodules.vtkRenderingCore import vtkCamera

        from .sun_study import _depth_actor, _depths, _pixels

        grow = side / max(size)
        self.w, self.h = max(2, int(round(size[0] * grow))), max(2, int(round(size[1] * grow)))
        V, F = np.asarray(V, float).reshape(-1, 3), np.asarray(F, np.int64).reshape(-1, 3)
        cam = vtkCamera()
        cam.DeepCopy(camera)
        along = (V - cam.GetPosition()) @ np.array(cam.GetDirectionOfProjection()) if len(V) else np.ones(1)
        self.far = max(float(along.max()) * 1.01, 0.1) + 0.1
        self.near = max(float(along.min()) * 0.9, self.far * 1e-4, 0.05)
        cam.SetClippingRange(self.near, self.far)
        self.M = _matrix(cam, self.w / self.h)
        self.z = np.full((self.h, self.w), np.inf)
        if len(F):
            plot = pv.Plotter(off_screen=True, window_size=(self.w, self.h), lighting="none")
            try:
                plot.render_window.SetMultiSamples(0)
                plot.set_background("white")
                _depth_actor(plot, pv.PolyData.from_regular_faces(V, F))
                plot.camera.DeepCopy(cam)
                plot.render_window.Render()
                self.z = _depths(_pixels(plot))
            finally:
                plot.close()

    def _metres(self, z):
        z = np.minimum(z, 1.0)
        return self.near * self.far / (self.far - z * (self.far - self.near))

    def sees(self, points) -> np.ndarray:
        """(n,) bool: nothing stands clearly in front of these points (those outside the picture: False)."""
        c = np.column_stack([points, np.ones(len(points))]) @ self.M.T
        good = c[:, 3] > 0
        c = c[:, :3] / np.where(good, c[:, 3], 1.0)[:, None]
        x, y = (c[:, 0] + 1) / 2 * self.w, (c[:, 1] + 1) / 2 * self.h
        good &= (x >= 0) & (x <= self.w) & (y >= 0) & (y <= self.h)
        ix, iy = np.clip(x, 0, self.w - 1).astype(int), np.clip(y, 0, self.h - 1).astype(int)
        there = np.zeros(len(points))
        for dx in (-1, 0, 1):  # the farthest of the pixels round it: a slanting face is not its own cover
            for dy in (-1, 0, 1):
                there = np.maximum(there, self.z[np.clip(iy + dy, 0, self.h - 1), np.clip(ix + dx, 0, self.w - 1)])
        away = self._metres((c[:, 2] + 1) / 2)
        return good & (away <= self._metres(there) + 0.02 + 1e-3 * away)
