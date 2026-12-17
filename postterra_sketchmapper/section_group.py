"""A section cut as things to work with: its outlines as free lines and its cut faces, in a group (no Qt)."""
from __future__ import annotations

import numpy as np
from shapely import affinity
from shapely.geometry import Polygon

from . import face_make
from . import lines3d as ln


def _rgb(colour) -> tuple:
    s = str(colour).lstrip("#")
    return tuple(int(s[k:k + 2], 16) for k in (0, 2, 4)) if len(s) == 6 else (90, 90, 90)


def make(prj, plane: dict | None = None, context=None) -> dict:
    """The cut of *plane* (by default the active section plane) through what is shown, as lines and faces in one new
    group. One undo step. {"group", "faces", "lines", "area"}."""
    from .section_export import cut_drawing, plane_axes
    from .solid_ops import _OneStep

    got = cut_drawing(prj, plane)  # (a ValueError says why there is nothing)
    if plane is None:
        plane = prj.section_plane or prj.section_planes[0]
    o, n = np.asarray(plane["origin"], float), np.asarray(plane["normal"], float)
    right, up = (np.asarray(a, float) for a in plane_axes(n)[:2])
    base = o - right * (o @ right) - up * (o @ up)  # (the drawing counts from the world's origin)
    frame = face_make.Plane(base, right, up, np.cross(right, up))
    made_faces, runs, area = [], [], 0.0
    with _OneStep(prj):
        for name, poly in got.faces:
            # (near its own corner: add_face keeps the numbers small on big map coordinates)
            x, y = poly.exterior.coords[0][:2]
            at = face_make.Plane(frame.world([(x, y)])[0], right, up, frame.n)
            local = affinity.translate(Polygon(poly), -x, -y)
            made_faces.append(face_make.add_face(prj, at, local, name=f"Cut {name}", color=_rgb(got.fill)).id)
            area += poly.area
            for ring in (poly.exterior, *poly.interiors):
                runs.append((frame.world(np.asarray(ring.coords)[:-1, :2]), True))
        for _name, line in got.lines:
            runs.append((frame.world(line), False))
        lines = [ln.add_lines(prj, runs, name="Cut lines").id]
        g = prj.make_group([], [*made_faces, *lines], name=f"Cut {got.name}", context=context)
    return {"group": g.id, "faces": made_faces, "lines": lines, "area": area}
