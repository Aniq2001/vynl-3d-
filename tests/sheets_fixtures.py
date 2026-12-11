"""Typed test designs for the drawing-sheets tests (built in code; St Peter is opened read-only)."""
from pathlib import Path

import numpy as np
import pytest
from shapely import affinity
from shapely.geometry import Polygon, box

from postterra_sketchmapper import outlines
from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.project import ModelObject, Project, _translation
from postterra_sketchmapper.roofs import RoofSpec

STPETER = Path(r"C:\Users\User\Documents\PostTerra SketchMapper Projects\St Peter Church Kuching"
               r"\St Peter Church Kuching.ptsm")


def box_mesh(x0, y0, z0, x1, y1, z1):
    """(V (8,3), F (12,3)) of a box, every face wound counter-clockwise seen from outside."""
    V = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                  [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], float)
    F = np.array([[0, 3, 2], [0, 2, 1],  # bottom (down)
                  [4, 5, 6], [4, 6, 7],  # top
                  [0, 1, 5], [0, 5, 4],  # front (-y)
                  [2, 3, 7], [2, 7, 6],  # back (+y)
                  [1, 2, 6], [1, 6, 5],  # right (+x)
                  [3, 0, 4], [3, 4, 7]], np.int64)  # left (-x)
    return V, F


def add_model(prj, name, V, F, source="", layer="0"):
    m = ModelObject(id=prj._next_model_id(), name=name,
                    parts=[MeshPart(vertices=np.asarray(V, float), faces=np.asarray(F, np.int64), name="p")],
                    matrix=_translation(0, 0, 0), source=source, layer=layer)
    prj.models.append(m)
    return m


def design_box():
    prj = Project()
    prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    return prj


def design_l_shape():
    prj = Project()
    prj.add_building(Polygon([(0, 0), (12, 0), (12, 5), (5, 5), (5, 10), (0, 10)]), 6.0, base_z=0.0)
    return prj


def design_courtyard():
    prj = Project()
    poly = Polygon(box(0, 0, 20, 16).exterior.coords, [list(box(6, 5, 14, 11).exterior.coords)[::-1]])
    prj.add_building(poly, 7.0, base_z=0.0)
    return prj


def design_gable():
    prj = Project()
    b = prj.add_building(box(0, 0, 10, 6), 4.0, base_z=0.0)
    prj.set_roof(b.id, RoofSpec("gable", rise=2.5))
    return prj


def _wall_with_windows():
    """One closed mesh: wall x 0..6, y 0..0.25, z 0..3 with two through holes x 1..2 and x 4..5, z 1..2.2."""
    T, D = 0.25, 3.0
    front = box(0, 0, 6, D).difference(box(1, 1, 2, 2.2)).difference(box(4, 1, 5, 2.2))
    tri = outlines.triangulate_polygon(front)  # (n, 3, 2) CCW seen from -y... (x, z)
    verts, faces, idx = [], [], {}

    def vid(x, y, z):
        k = (round(x, 9), round(y, 9), round(z, 9))
        if k not in idx:
            idx[k] = len(verts)
            verts.append(k)
        return idx[k]

    for t in tri:  # front face at y = 0, normal -y: (x, z) CCW looks from -y side as clockwise -> reverse
        a, b, c = (vid(x, 0.0, z) for x, z in t)
        faces.append([a, c, b])
        a, b, c = (vid(x, T, z) for x, z in t)  # back face at y = T, normal +y
        faces.append([a, b, c])
    for hole in (box(1, 1, 2, 2.2), box(4, 1, 5, 2.2)):  # reveals (face towards the opening's middle)
        p = list(hole.exterior.coords)[:-1]  # CCW in (x, z)
        for (x0, z0), (x1, z1) in zip(p, p[1:] + p[:1]):
            a, b, c, d = vid(x0, 0, z0), vid(x1, 0, z1), vid(x1, T, z1), vid(x0, T, z0)
            faces += [[a, c, b], [a, d, c]]
    outer = list(box(0, 0, 6, D).exterior.coords)[:-1]  # bottom, right, top, left sides (CCW in x, z)
    for (x0, z0), (x1, z1) in zip(outer, outer[1:] + outer[:1]):
        a, b, c, d = vid(x0, 0, z0), vid(x1, 0, z1), vid(x1, T, z1), vid(x0, T, z0)
        faces += [[a, b, c], [a, c, d]]
    V = np.array(verts, float)
    F = np.array(faces, np.int64)
    return _orient_outward(V, F)


def _orient_outward(V, F):
    """Flip every triangle the wrong way so the mesh's signed volume is positive (outward winding)."""
    p = V[F]
    vol = np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() / 6.0
    return (V, F[:, ::-1].copy()) if vol < 0 else (V, F)


def design_wall_with_windows():
    prj = Project()
    V, F = _wall_with_windows()
    add_model(prj, "Wall", V, F)
    return prj


def design_two_buildings():
    prj = Project()
    prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    prj.add_building(affinity.translate(Polygon([(0, 0), (12, 0), (12, 5), (5, 5), (5, 10), (0, 10)]), 20, 0),
                     9.0, base_z=0.0)
    return prj


def design_with_door():
    prj = design_box()
    V, F = box_mesh(4.0, -0.05, 0.0, 4.9, 0.05, 2.1)
    add_model(prj, "Door", V, F, source="design:door_panel")
    return prj


def room_ring_mesh(x0, y0, x1, y1, t, h):
    """(V, F) of one closed solid: a walled room x0..x1, y0..y1 with walls t thick and h high (outer and inner side,
    top and bottom), wound outwards."""
    outer = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    inner = [(x0 + t, y0 + t), (x1 - t, y0 + t), (x1 - t, y1 - t), (x0 + t, y1 - t)]
    V = np.array([(x, y, z) for z in (0.0, h) for x, y in outer + inner], float)
    F = []
    for i in range(4):
        j = (i + 1) % 4
        F += [(i, j, 8 + j), (i, 8 + j, 8 + i)]                  # outer side
        F += [(4 + j, 4 + i, 12 + i), (4 + j, 12 + i, 12 + j)]  # inner side
        F += [(8 + i, 8 + j, 12 + j), (8 + i, 12 + j, 12 + i)]  # top
        F += [(j, i, 4 + i), (j, 4 + i, 4 + j)]                  # bottom
    return V, np.array(F, np.int64)


def design_room_cross_wall_pilaster():
    """One model: a walled room 10 x 6 m (walls 0.3 m, one solid) plus a cross wall and a pilaster, each its own
    solid, standing inside the room's outer outline and reaching into the room."""
    prj = Project()
    parts = [room_ring_mesh(0, 0, 10, 6, 0.3, 3), box_mesh(5, 0.1, 0, 5.3, 5.9, 3), box_mesh(2, 0.1, 0, 2.6, 0.7, 3)]
    V = np.vstack([v for v, _f in parts])
    offs = np.cumsum([0] + [len(v) for v, _f in parts[:-1]])
    F = np.vstack([f + o for (_v, f), o in zip(parts, offs)])
    add_model(prj, "Room, cross wall and pilaster", V, F)
    return prj


def stpeter_or_skip():
    if not STPETER.exists():
        pytest.skip("St Peter project not available")
    return Project.open(STPETER)
