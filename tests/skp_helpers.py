"""Shared helpers for the .skp tests (test files import this as ``from skp_helpers import ...``)."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent / "data" / "skp"
# 2021+ files kept as cross-checks for the reader (everything else in DATA is a 2013-2020 file).
CROSS_CHECK = {"nesting_2021.skp", "face_colors_2021.skp", "instance_scale_term_2021.skp", "texture_tiff_2021.skp"}

INCH = 0.0254
IN2 = 0.0254 ** 2  # a square inch in square metres

_VERSION = re.compile(r"\{\d+\.\d+\.\d+\}")


def header_version(path) -> str:
    """The ``{major.minor.build}`` in the file's first 512 bytes read as UTF-16-LE; "" when absent."""
    with open(path, "rb") as f:
        head = f.read(512)
    m = _VERSION.search(head.decode("utf-16-le", errors="ignore"))
    return m.group(0) if m else ""


def header_major(path) -> int:
    v = header_version(path)
    return int(v[1:].split(".")[0]) if v else 0


# ---------------------------------------------------------------- models
def _corners(part) -> np.ndarray:
    """(K, 3, 3): the three corners of each triangle of a MeshPart."""
    return np.asarray(part.vertices, float)[np.asarray(part.faces, np.int64).reshape(-1, 3)]


def model_area(m) -> float:
    """Total area of a MeshModel's triangles, in m²."""
    total = 0.0
    for p in m.parts:
        t = _corners(p)
        total += 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum()
    return float(total)


def model_box(m):
    """(lo, hi): the corners of a MeshModel's bounding box, in the file's own metres (``m.offset`` added back)."""
    v = np.vstack([np.asarray(p.vertices, float) for p in m.parts]) + np.asarray(m.offset, float)
    return v.min(axis=0), v.max(axis=0)


def triangle_normals(part) -> np.ndarray:
    """(K, 3) unit normals of a MeshPart's triangles (by their corner order)."""
    t = _corners(part)
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def textured_part(m):
    """The one part of a MeshModel that carries an image."""
    found = [p for p in m.parts if p.image is not None]
    assert len(found) == 1, f"{len(found)} parts carry an image"
    return found[0]


def reference(path):
    """OpenSKP's own reading, with no triangulation: (area m², lo, hi) of every visible face, walked with
    _core.transform_point / _core.multiply_matrices (hidden faces and hidden instances skipped, depth 64);
    area = Newell area of the outer loop minus its holes', loops turned to points with reconstruct_loop_vertices.
    A face with a loop that can't be followed is left out. lo and hi are None when no face is visible."""
    from postterra_sketchmapper.third_party.openskp import _core
    from postterra_sketchmapper.third_party.openskp._face_groups import reconstruct_loop_vertices
    from postterra_sketchmapper.third_party.openskp.model import SkpFile

    model = SkpFile.open(path).parse()
    area, corners = 0.0, []

    def newell_area(points):
        p = np.asarray(points, float)
        return 0.5 * float(np.linalg.norm(np.cross(p, np.roll(p, -1, axis=0)).sum(axis=0)))

    def walk(definition, matrix, depth):
        nonlocal area
        if depth > 64:
            return
        edges = {eid: (e.v1_id, e.v2_id) for eid, e in definition.edges.items()}
        verts = definition.vertices
        for face in definition.faces.values():
            if face.hidden:
                continue
            # a face with a loop that can't be followed (an edge or corner it doesn't know, under 3 corners) is no
            # face: OpenSKP's triangulator drops one with an unknown corner, and without its hole it would be wrong
            used = [edges.get(eid) for loop in face.loops for eid, _o in loop]
            if not face.loops or any(e is None or e[0] not in verts or e[1] not in verts for e in used):
                continue
            loops = [reconstruct_loop_vertices(loop, edges) for loop in face.loops]
            if any(len(lp) < 3 for lp in loops):
                continue
            rings = [[_core.transform_point((verts[v].x, verts[v].y, verts[v].z), matrix) for v in lp]
                     for lp in loops]
            area += newell_area(rings[0]) - sum(newell_area(r) for r in rings[1:])
            for r in rings:
                corners.extend(r)
        for inst in definition.instances:
            child = model.definitions.get(inst.ref_idx)
            if inst.hidden or child is None:
                continue
            walk(child, _core.multiply_matrices(matrix, inst.matrix), depth + 1)

    walk(model.root, None, 0)
    if not corners:
        return 0.0, None, None
    c = np.asarray(corners, float) * INCH
    return area * IN2, c.min(axis=0), c.max(axis=0)
