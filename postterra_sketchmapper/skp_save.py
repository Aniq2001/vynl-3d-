"""Save the design as a SketchUp file (.skp) without Trimble's SDK: SketchUp 2017 format, through OpenSKP's writer
(vendored in third_party/openskp, MIT).

skp.export_skp still saves with the SDK writer when the SketchUp C SDK is set up; with the "skp_open" feature on and
no SDK it comes here. The file shows metres. Every scene item with triangles becomes one material, named after the
item and its place in the list ("Wall_3"): its colour and opacity, or its image as a PNG, one tile 1 m (39.37 in)
wide. Then one group per item, named after it ("Surface 4" when it has no name), holds its faces, front and back
painted with that material. Corners are written in inches, the offset (metres) added first.

The writer stores true flat faces, so an item's triangles are joined back into them:
1. Corners within 1e-6 m are welded (a textured item's triangles each get their own corners first, as skp._fill
   does, so every corner keeps its own u/v). Triangles without area are dropped.
2. Flat regions: triangles join across an edge exactly two of them share (walked both ways) when their unit normals
   agree (dot >= 0.999999), every corner lies within 1e-5 inch of the region's first triangle's plane and, when
   textured, the affine u/v map of that first triangle gives the neighbour's corner u/v within 1e-6.
3. A region's outline: its edges used by one of its triangles, in the triangles' winding, chained into loops. The
   loop with the largest area is the outer one, the others are holes, except a loop no wider than 1e-5 inch (its
   corners on one line, left by a T-junction inside the flat area): it covers nothing and is left out, the junction's
   corner with it, so no edges lie on top of each other. A corner two outline edges leave (the outline
   touches itself there) is a pinch: that region is written triangle by triangle, and so is one whose loops don't
   wind the way an outline and its holes do (overlapping triangles).
4. Each region is one face, textured ones placed by the u/v of their first triangle's three corners. When those u/v
   have no area (on one line or one point, as where an atlas texture gives a patch one texel), no position can be
   fitted: the face keeps the textured material without one (SketchUp's default projection), never left out. When
   the writer refuses a face (it checks everything before writing a byte, so the file stays whole), its triangles are
   written one by one, one refused with its texture position tried again without it, and any it still refuses are
   left out, with a warning in the log.
"""
from __future__ import annotations

import io
import logging
import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

BIG = 1_000_000  # triangles: saving more says how long it takes
SECONDS_PER_TRIANGLE = 31e-6  # measured: a 4M-triangle design takes about 2 minutes ...
BYTES_PER_TRIANGLE = 1.5e3  # ... and 6 GB of memory
INCH = 0.0254  # metres
TILE = 1.0 / INCH  # inches: one tile of a texture covers 1 m
SAME_WAY = 0.999999  # dot product of two unit normals facing the same way
ON_PLANE = 1e-5  # inches from the plane of a region's first triangle
SAME_UV = 1e-6  # u/v (in tiles) the first triangle's map may miss a neighbour's corner by
NO_AREA = 1e-8  # in²: twice a triangle's area, or its u/v determinant, below this is none (the writer's limit: 1e-9)


def save(objects, path, offset=None) -> None:
    """Write SceneObjects (local metres, Z up) as a SketchUp 2017 file at *path*: one material and one named group per
    item that has triangles, *offset* (metres) added to every corner. The file is written beside *path* and then
    replaces it, so a save that fails keeps the old file."""
    from .export import _safe, base_rgba
    from .third_party.openskp import create

    shift = np.zeros(3) if offset is None else np.asarray(offset, float).reshape(3)
    builder = create.create()
    builder.set_document_options(length_unit=4)  # metres
    items, faces, split, lost = [], 0, 0, 0
    for i, o in enumerate(objects):  # every material before the first group: the writer's rule
        png = _png(o.image) if o.uv is not None and o.image is not None else None
        mesh = _Mesh(o, shift, textured=png is not None)
        if not len(mesh.tris):
            continue
        name = f"{_safe(o.name)}_{i}"
        opacity = float(o.opacity) if float(o.opacity) < 1.0 else None
        if png is not None:
            mat = builder.add_texture_material_bytes(name, png, applied_width=TILE, applied_height=TILE,
                                                     opacity=opacity)
        else:
            rgb = tuple(min(255, max(0, int(c))) for c in base_rgba(o)[:3])
            mat = builder.add_material(name, rgb, opacity=opacity)
        items.append((str(o.name or f"Surface {i + 1}"), mesh, mat))
    for name, mesh, mat in items:
        with builder.add_group(name) as group:
            f, s, n = _write(group, mat, mesh, create.SkpWriteError)
        faces, split, lost = faces + f, split + s, lost + n
    data = builder.to_bytes()  # built whole before the file is touched
    with replacing(path) as part:
        part.write_bytes(data)
    log.debug("%s: %d faces in %d groups, %d flat areas written triangle by triangle.", Path(path).name, faces,
              len(items), split)
    if lost:
        log.warning("%s: %d triangle%s could not be written and %s left out.", Path(path).name, lost,
                    "s" if lost != 1 else "", "were" if lost != 1 else "was")


@contextmanager
def replacing(path):
    """A new file beside *path* to write into (yielded as a Path), which then replaces *path* in one step: a save
    that fails part way leaves the old file as it was, and nothing beside it."""
    path = Path(path)
    fd, part = tempfile.mkstemp(prefix=f"~{path.stem}.", suffix=path.suffix, dir=path.parent)
    os.close(fd)
    try:
        yield Path(part)
        if path.exists():  # the old file's permissions (mkstemp's own file is the owner's only)
            shutil.copymode(path, part)
        else:
            os.chmod(part, 0o644)
        os.replace(part, path)
    except BaseException:
        try:
            os.chmod(part, 0o600)  # Windows won't remove a file left read-only (copied from a read-only old one)
            os.unlink(part)
        except OSError:
            pass
        raise


def busy_label(label: str, project) -> str:
    """The busy line for saving *project* as SketchUp: *label* ("Saving SKP…"), or for a design of over BIG triangles
    (its models' triangles; drawn buildings are few) how many and about how long and how much memory it takes."""
    n = sum(int(m.triangles) for m in getattr(project, "models", ()))
    if n < BIG:
        return label
    minutes = max(1, round(n * SECONDS_PER_TRIANGLE / 60))
    gb = max(1, round(n * BYTES_PER_TRIANGLE / 1e9))
    return (f"{label.rstrip('…')}: {n:,} triangles, about {minutes} minute{'s' if minutes != 1 else ''} and {gb} GB "
            "of memory…")


def _png(image) -> bytes | None:
    """The image as PNG bytes; None when it can't be one (the item is then saved in its colour)."""
    from PIL import Image

    try:
        a = np.asarray(image, np.uint8)
        a = a[..., 0] if a.ndim == 3 and a.shape[2] == 1 else a
        buf = io.BytesIO()
        Image.fromarray(np.ascontiguousarray(a)).save(buf, format="PNG")
        return buf.getvalue()
    except (ValueError, TypeError, OSError):
        return None


class _Mesh:
    """An item's triangles ready for the writer (step 1): the welded corners as point tuples in inches (equal corners
    are the same tuple, so the writer shares them), the triangles kept (rows into them), their unit normals and,
    when textured, the u/v of their three corners and whether those can place the texture (*placed*: u/v with area)."""

    def __init__(self, o, shift, textured):
        from .skp import _weld

        faces = np.asarray(o.faces, np.int64).reshape(-1, 3)
        self.points, self.uv, self.placed = [], None, None
        self.tris, self.normals = np.zeros((0, 3), np.int64), np.zeros((0, 3))
        if not len(faces):
            return
        v = np.asarray(o.vertices, float).reshape(-1, 3) + shift
        if textured:  # each triangle its own corners first, so each corner keeps its own u/v
            verts, tris = _weld(v[faces].reshape(-1, 3), np.arange(faces.size, dtype=np.int64).reshape(-1, 3))
            uv = np.asarray(o.uv, float)[faces]
        else:
            verts, tris = _weld(v, faces)
            uv = None
        pts = verts / INCH
        t = pts[tris]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        size = np.linalg.norm(n, axis=1)
        keep = size >= NO_AREA
        if uv is not None:
            d1, d2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
            placed = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) * TILE * TILE >= NO_AREA
            self.uv, self.placed = uv[keep], placed[keep]
        self.points = [tuple(p) for p in pts.tolist()]
        self.tris = tris[keep]
        self.normals = n[keep] / size[keep, None]


def _neighbours(tris, n_points) -> list:
    """For each triangle, the ones across its edges that exactly two triangles share, walked both ways."""
    a, b = tris.ravel(), tris[:, [1, 2, 0]].ravel()  # edge k of triangle i is half-edge 3i + k
    key = np.minimum(a, b) * n_points + np.maximum(a, b)
    order = np.argsort(key, kind="stable")
    k = key[order]
    first = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
    pairs = first[np.diff(np.r_[first, len(k)]) == 2]
    h0, h1 = order[pairs], order[pairs + 1]
    both_ways = a[h0] == b[h1]
    out = [[] for _ in range(len(tris))]
    for x, y in zip((h0[both_ways] // 3).tolist(), (h1[both_ways] // 3).tolist()):
        out[x].append(y)
        out[y].append(x)
    return out


def _uv_test(corners, uv):
    """A test: do a triangle's corner u/v follow the affine u/v map of this one (corners in inches) within SAME_UV?"""
    p, q = np.asarray(corners, float), np.asarray(uv, float)
    e = p[1:] - p[0]
    m = ((q[1:] - q[0]).T @ np.linalg.pinv(e @ e.T) @ e).tolist()  # u/v per inch along the plane
    (x0, y0, z0), (u0, v0) = p[0].tolist(), q[0].tolist()
    (a, b, c), (d, e_, f) = m

    def follows(points, uvs):
        for (x, y, z), (u, v) in zip(points, uvs):
            dx, dy, dz = x - x0, y - y0, z - z0
            if abs(u0 + a * dx + b * dy + c * dz - u) > SAME_UV or abs(v0 + d * dx + e_ * dy + f * dz - v) > SAME_UV:
                return False
        return True

    return follows


def _regions(mesh, tris, uv):
    """The flat regions (step 2): lists of triangle rows, each starting with its first triangle."""
    P, normals = mesh.points, mesh.normals.tolist()
    near = _neighbours(mesh.tris, len(P))
    taken = [False] * len(tris)
    for s in range(len(tris)):
        if taken[s]:
            continue
        taken[s] = True
        region, todo = [s], [s]
        nx, ny, nz = normals[s]
        x0, y0, z0 = P[tris[s][0]]
        follows = _uv_test([P[c] for c in tris[s]], uv[s]) if uv is not None else None
        while todo:
            t = todo.pop()
            ax, ay, az = normals[t]
            for w in near[t]:
                if taken[w]:
                    continue
                bx, by, bz = normals[w]
                if ax * bx + ay * by + az * bz < SAME_WAY:
                    continue
                corners = [P[c] for c in tris[w]]
                if any(abs((x - x0) * nx + (y - y0) * ny + (z - z0) * nz) > ON_PLANE for x, y, z in corners):
                    continue
                if follows is not None and not follows(corners, uv[w]):
                    continue
                taken[w] = True
                region.append(w)
                todo.append(w)
        yield region


def _signed_area(P, loop, normal) -> float:
    p = np.asarray([P[c] for c in loop], float)
    p -= p[0]
    return 0.5 * float(np.cross(p, np.roll(p, -1, axis=0)).sum(axis=0) @ normal)


def _slit(P, loop) -> bool:
    """Whether a loop is no wider than ON_PLANE: its corners on one line, as a T-junction inside a flat area leaves
    (one side of an edge cut at an extra corner, the other not). It covers nothing, so it is no hole."""
    p = np.asarray([P[c] for c in loop], float)
    p -= p[0]
    far = p[int(np.argmax((p * p).sum(axis=1)))]
    length = float(np.sqrt(far @ far))
    if length == 0.0:
        return True
    off = p - np.outer(p @ far / length, far / length)  # how far each corner is from the line
    return float(np.sqrt((off * off).sum(axis=1)).max()) <= ON_PLANE


def _outline(P, tris, region, normal):
    """(outer loop, holes) of a region as corner rows (step 3); None when it must go triangle by triangle."""
    if len(region) == 1:
        return list(tris[region[0]]), []
    used = {}
    for t in region:
        a, b, c = tris[t]
        for x, y in ((a, b), (b, c), (c, a)):
            k = (x, y) if x < y else (y, x)
            used[k] = used.get(k, 0) + 1
    nxt, into = {}, set()
    for t in region:
        a, b, c = tris[t]
        for x, y in ((a, b), (b, c), (c, a)):
            if used[(x, y) if x < y else (y, x)] == 1:
                if x in nxt or y in into:  # a pinch: two outline edges leave (or reach) one corner
                    return None
                nxt[x] = y
                into.add(y)
    if into != nxt.keys():
        return None
    loops, seen = [], set()
    for start in nxt:
        if start in seen:
            continue
        loop, cur = [], start
        while cur not in seen:
            seen.add(cur)
            loop.append(cur)
            cur = nxt[cur]
        if cur != start:
            return None
        loops.append(loop)
    if not loops:
        return None
    areas = [_signed_area(P, loop, normal) for loop in loops]
    outer = max(range(len(loops)), key=lambda i: abs(areas[i]))
    holes = [i for i in range(len(loops)) if i != outer and not _slit(P, loops[i])]  # a slit's area sign is noise
    if areas[outer] <= 0 or any(areas[i] >= 0 for i in holes):
        return None  # loops that don't wind as an outline and its holes: overlapping triangles
    return loops[outer], [loops[i] for i in holes]


def _write(group, mat, mesh, refused) -> tuple[int, int, int]:
    """Write an item's regions into its group (step 4): (faces written, regions written triangle by triangle,
    triangles left out)."""
    P, tris = mesh.points, mesh.tris.tolist()
    uv = [[tuple(q) for q in t] for t in mesh.uv.tolist()] if mesh.uv is not None else None
    placed = mesh.placed.tolist() if uv is not None else None

    def pins(t):
        """Triangle t's corners with their u/v; None (the default projection) when untextured or they have no area."""
        return [(P[c], q) for c, q in zip(tris[t], uv[t])] if uv is not None and placed[t] else None

    def add(points, holes, pin) -> bool:
        try:
            group.add_face(points, material=mat, back_material=mat, holes=holes, front_uv=pin, back_uv=pin)
            return True
        except refused:
            return False

    faces = split = lost = 0
    for region in _regions(mesh, tris, uv):
        outline = _outline(P, tris, region, mesh.normals[region[0]])
        if outline is not None:
            outer, holes = outline
            if add([P[c] for c in outer], [[P[c] for c in h] for h in holes], pins(region[0])):
                faces += 1
                continue
        split += len(region) > 1
        for t in region:
            corners, pin = [P[c] for c in tris[t]], pins(t)
            if add(corners, [], pin) or (pin is not None and add(corners, [], None)):  # else without its position
                faces += 1
            else:
                lost += 1
    return faces, split, lost
