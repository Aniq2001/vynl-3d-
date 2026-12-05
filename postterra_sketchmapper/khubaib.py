"""Khubaib: the scale figure that stands by the origin of a new design and says hi.

He is a flat cut-out (as SketchUp's people are), drawn here with Qt paths in a cartoon style: a black outline round
flat colours. The mesh follows his outline exactly (the picture's outside is never drawn), so no see-through texture
is needed and the view stays fast. He goes into the design as a component that always faces the camera, so he can
be selected, moved, copied, deleted, saved and undone like any other component.

Sizes are in centimetres while drawing (y down, x = 0 through the middle of his body); he is 1.77 m tall."""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

NAME = "Khubaib"
SOURCE = "figure:khubaib"  # ModelObject.source of his model, so the window can find him
KIND = "Scale figure"  # ComponentDef.attributes["type"]
DESCRIPTION = "Scale figure, 1.77 m tall. He always turns to face you; delete him when you don't need him."
PX_PER_CM = 6.0
OUTLINE = 0.8  # cm: the black line round each shape
DETAIL = 0.45  # cm: lines inside the shapes
FEET = 175.4  # cm: y of the soles (the figure stands on z = 0 there)
CANVAS = (-32.0, -2.0, 32.0, 177.0)  # cm: x0, y0, x1, y1 of the picture
SPOT = (-2.0, -1.0)  # metres: where he stands in a new design (front-left of the origin)
HEAD_TOP = 1.77  # metres above his feet

INK = (22, 22, 26)
SKIN, SKIN_SHADE = (196, 136, 92), (166, 108, 70)
HAIR = (40, 31, 28)
LIPS = (150, 82, 72)
SHIRT, SHIRT_SHADE, COLLAR = (28, 108, 150), (21, 86, 122), (42, 130, 174)
TROUSERS, TROUSERS_SHADE = (192, 165, 118), (163, 137, 94)
BELT, BUCKLE = (84, 55, 38), (200, 200, 196)
SHOE, SOLE = (244, 244, 240), (96, 96, 102)
PLAN, PLAN_END, PLAN_TIE = (182, 212, 238), (236, 244, 250), (210, 70, 60)
LOGO, LOGO_MARK = (250, 250, 250), (232, 120, 40)


# =========================================================================== the drawing
def _smooth_path(points, closed=True):
    """A QPainterPath through *points*: (x, y) bends smoothly, (x, y, 'c') is a sharp corner."""
    from PySide6 import QtGui

    pts = [(float(p[0]), float(p[1])) for p in points]
    corner = [len(p) > 2 for p in points]
    n = len(pts)
    path = QtGui.QPainterPath()
    path.moveTo(*pts[0])

    def tangent(i):
        if corner[i % n] or (not closed and i in (0, n - 1)):
            return 0.0, 0.0
        a, b = pts[(i - 1) % n], pts[(i + 1) % n]
        return (b[0] - a[0]) / 6.0, (b[1] - a[1]) / 6.0

    for i in range(n if closed else n - 1):
        p1, p2 = pts[i], pts[(i + 1) % n]
        t1, t2 = tangent(i), tangent(i + 1)
        path.cubicTo(p1[0] + t1[0], p1[1] + t1[1], p2[0] - t2[0], p2[1] - t2[1], p2[0], p2[1])
    if closed:
        path.closeSubpath()
    return path


def _ellipse(cx, cy, w, h):
    from PySide6 import QtCore, QtGui

    path = QtGui.QPainterPath()
    path.addEllipse(QtCore.QPointF(cx, cy), w / 2.0, h / 2.0)
    return path


def _mirror(points):
    """The same shape on his other side, in the same turning order."""
    return [(-p[0], p[1], *p[2:]) for p in reversed(points)]


def _layers():
    """[(path, fill rgb or None, line width cm, part of the outline)] in drawing order, back to front."""
    L = []

    def shape(path, fill, width=OUTLINE, solid=True):
        L.append((path, fill, width, solid))

    def line(points, width=DETAIL, colour=None):
        L.append((_smooth_path(points, closed=False), None, width, False) if colour is None
                 else (_smooth_path(points, closed=False), ("line", colour), width, False))

    # --- arms behind the shirt: his right hand (viewer's left) goes into the trouser pocket
    shape(_smooth_path([(-25.8, 50.4, "c"), (-25.6, 60), (-24.2, 71), (-21.8, 81), (-17.6, 89.5, "c"),
                        (-13.6, 87.5, "c"), (-16.4, 78), (-18.4, 66), (-18.8, 52.2, "c")]), SKIN)
    # his left arm (viewer's right) hangs down to the hand that holds a rolled plan
    shape(_smooth_path([(18.8, 52.2, "c"), (18.9, 63), (19.6, 73), (20.0, 81, "c"), (25.2, 81.6, "c"),
                        (26.6, 72), (26.6, 61), (25.9, 50.4, "c")]), SKIN)
    # --- neck
    shape(_smooth_path([(-4.4, 21.5, "c"), (4.4, 21.5, "c"), (4.9, 30.5, "c"), (-4.9, 30.5, "c")]), SKIN)
    shape(_smooth_path([(-4.6, 25.5, "c"), (0, 27.2), (4.6, 25.5, "c"), (4.8, 29.6, "c"), (-4.8, 29.6, "c")]),
          SKIN_SHADE, 0.0, False)
    # --- trousers (chinos), then the belt
    shape(_smooth_path([(-17.4, 80, "c"), (17.4, 80, "c"), (17.9, 92), (17.3, 110), (16.3, 130), (15.4, 150),
                        (15.4, 166.2, "c"), (4.4, 166.6, "c"), (3.6, 150), (2.8, 130), (1.7, 105), (0, 96.5, "c"),
                        (-1.7, 105), (-2.8, 130), (-3.6, 150), (-4.4, 166.6, "c"), (-15.4, 166.2, "c"), (-15.4, 150),
                        (-16.3, 130), (-17.3, 110), (-17.9, 92)]), TROUSERS)
    shape(_smooth_path([(8.6, 98, "c"), (13.6, 112), (14.2, 140), (13.2, 163, "c"), (15.2, 163, "c"), (16.2, 130),
                        (17.4, 106), (17.6, 92, "c")]), TROUSERS_SHADE, 0.0, False)  # the far side of his left leg
    shape(_smooth_path([(-1.6, 104.5, "c"), (-2.6, 128), (-3.4, 150), (-4.2, 163, "c"), (-7.0, 163, "c"),
                        (-5.6, 140), (-4.0, 116)]), TROUSERS_SHADE, 0.0, False)  # inside of his right leg
    line([(-15.8, 84.4), (-13.8, 89), (-11.6, 95.5)])  # pocket the hand goes into
    line([(15.8, 84.4), (13.8, 89), (11.6, 95.5)])
    line([(0.4, 84.4), (0.9, 91), (0.2, 96)])  # fly
    line([(-10.5, 112), (-10.2, 135), (-9.8, 158)], 0.35, TROUSERS_SHADE)  # creases
    line([(10.5, 112), (10.2, 135), (9.8, 158)], 0.35, TROUSERS_SHADE)
    shape(_smooth_path([(-17.5, 79.6, "c"), (17.5, 79.6, "c"), (17.7, 84.4, "c"), (-17.7, 84.4, "c")]), BELT)
    shape(_smooth_path([(-2.3, 79.9, "c"), (2.3, 79.9, "c"), (2.3, 84.1, "c"), (-2.3, 84.1, "c")]), BUCKLE, 0.4)
    # --- shoes (white trainers, grey soles), toes turned a little outwards
    left_shoe = [(-15.6, 164.4, "c"), (-4.4, 164.4, "c"), (-3.6, 168.5), (-4.0, 172.6, "c"), (-20.2, 172.6, "c"),
                 (-20.0, 170.2), (-17.6, 167.2)]
    shape(_smooth_path(left_shoe), SHOE)
    shape(_smooth_path(_mirror(left_shoe)), SHOE)
    left_sole = [(-20.4, 172.2, "c"), (-3.8, 172.2, "c"), (-3.9, 174.6), (-5.0, 175.4, "c"), (-19.2, 175.4, "c"),
                 (-20.6, 174.2)]
    shape(_smooth_path(left_sole), SOLE)
    shape(_smooth_path(_mirror(left_sole)), SOLE)
    for s in (1, -1):  # laces
        for y in (166.6, 168.8):
            line([(s * -11.6, y), (s * -8.4, y + 0.4)], 0.4)
    # --- shirt (a polo), its shade, collar, buttons and a small logo
    shape(_smooth_path([(-5.2, 27.2, "c"), (-13, 29.0), (-20.6, 31.4), (-23.8, 36.5), (-25.6, 44.5),
                        (-26.4, 51.4, "c"), (-18.4, 53.0, "c"), (-17.8, 47.5), (-17.5, 58), (-17.6, 70),
                        (-17.3, 81.5, "c"), (0, 82.4), (17.3, 81.5, "c"), (17.6, 70), (17.5, 58), (17.8, 47.5),
                        (18.4, 53.0, "c"), (26.4, 51.4, "c"), (25.6, 44.5), (23.8, 36.5), (20.6, 31.4), (13, 29.0),
                        (5.2, 27.2, "c"), (2.4, 31.5), (0, 34.0, "c"), (-2.4, 31.5)]), SHIRT)
    shape(_smooth_path([(12.4, 47.0, "c"), (14.6, 60), (14.2, 72), (12.8, 81.2, "c"), (17.2, 81.0, "c"), (17.5, 66),
                        (17.4, 52), (17.6, 47.4, "c")]), SHIRT_SHADE, 0.0, False)
    shape(_smooth_path([(20.6, 37.4, "c"), (23.2, 43.5), (24.2, 51.6, "c"), (26.2, 51.2, "c"), (25.4, 44.0),
                        (23.6, 37.0), (21.8, 33.4, "c")]), SHIRT_SHADE, 0.0, False)
    line([(-17.8, 47.5), (-18.6, 51.8)], 0.4)  # sleeve seams
    line([(17.8, 47.5), (18.6, 51.8)], 0.4)
    collar = [(-5.4, 26.6, "c"), (-9.8, 28.2), (-8.6, 32.4, "c"), (-0.6, 35.4, "c"), (-2.6, 31.4)]
    shape(_smooth_path(collar), COLLAR, 0.6)
    shape(_smooth_path(_mirror(collar)), COLLAR, 0.6)
    line([(0, 35.0), (0, 43.5)], 0.4)  # placket
    for y in (38.0, 41.6):
        shape(_ellipse(0.9, y, 1.1, 1.1), LOGO, 0.3, False)
    shape(_smooth_path([(6.6, 39.2, "c"), (11.4, 39.2, "c"), (11.4, 43.4, "c"), (6.6, 43.4, "c")]), LOGO, 0.35, False)
    shape(_smooth_path([(7.3, 42.6, "c"), (7.3, 40.9, "c"), (9.0, 39.7, "c"), (10.7, 40.9, "c"), (10.7, 42.6, "c")]),
          LOGO_MARK, 0.0, False)  # a little house: the PostTerra kind of thing he builds
    # --- the rolled plan in his left hand, then the hand round it
    roll = [(23.2, 64.0, "c"), (28.4, 65.4, "c"), (23.0, 113.0, "c"), (17.8, 111.6, "c")]
    shape(_smooth_path(roll), PLAN)
    shape(_ellipse(25.8, 64.7, 5.4, 2.2), PLAN_END, 0.45)
    line([(24.5, 70.5), (22.2, 108.5)], 0.35, (150, 182, 212))
    shape(_smooth_path([(17.8, 101.6, "c"), (23.0, 103.0, "c"), (22.7, 105.4, "c"), (17.5, 104.0, "c")]), PLAN_TIE,
          0.35)
    shape(_smooth_path([(19.4, 80.6), (22.8, 79.8), (26.0, 81.6), (26.4, 86.0), (24.4, 89.4), (20.6, 89.0),
                        (19.0, 85.6)]), SKIN)
    line([(20.2, 84.4), (23.4, 84.8)], 0.4)  # fingers round the roll
    line([(20.4, 86.8), (23.6, 87.0)], 0.4)
    # --- head: ears, face, hair, beard, then the face's details
    shape(_ellipse(-8.3, 13.6, 3.4, 5.8), SKIN)
    shape(_ellipse(8.3, 13.6, 3.4, 5.8), SKIN)
    shape(_smooth_path([(0, 2.8), (6.6, 4.4), (8.3, 10), (8.1, 16.2), (6.1, 21.8), (0, 24.8), (-6.1, 21.8),
                        (-8.1, 16.2), (-8.3, 10), (-6.6, 4.4)]), SKIN)
    hair = [(-8.7, 13.2, "c"), (-9.2, 7.0), (-7.4, 2.4), (-3.6, 0.2), (0.6, -0.4), (4.6, 0.4), (7.8, 2.6), (9.2, 6.6),
            (8.7, 13.2, "c"), (7.7, 9.6, "c"), (6.4, 6.6), (3.2, 5.0), (0.8, 5.6, "c"), (-2.4, 4.8), (-5.8, 6.2),
            (-7.6, 9.4, "c")]
    shape(_smooth_path(hair), HAIR)
    beard = [(-8.2, 13.0, "c"), (-8.6, 17.4), (-7.2, 22.8), (-4.0, 26.6), (0, 27.9), (4.0, 26.6), (7.2, 22.8),
             (8.6, 17.4), (8.2, 13.0, "c"), (7.0, 15.4), (5.8, 18.0), (3.6, 18.0), (1.6, 17.2), (0, 17.6, "c"),
             (-1.6, 17.2), (-3.6, 18.0), (-5.8, 18.0), (-7.0, 15.4)]
    shape(_smooth_path(beard), HAIR)
    shape(_smooth_path([(-2.8, 20.2, "c"), (0, 19.6), (2.8, 20.2, "c"), (1.6, 21.9), (0, 22.3), (-1.6, 21.9)]),
          LIPS, 0.35, False)  # a smile in the beard
    shape(_smooth_path([(-5.6, 9.6, "c"), (-3.6, 8.6), (-1.4, 9.2, "c"), (-1.6, 10.3, "c"), (-3.6, 9.9),
                        (-5.4, 10.7, "c")]), HAIR, 0.0, False)  # eyebrows
    shape(_smooth_path([(5.6, 9.6, "c"), (5.4, 10.7, "c"), (3.6, 9.9), (1.6, 10.3, "c"), (1.4, 9.2, "c"),
                        (3.6, 8.6)]), HAIR, 0.0, False)
    shape(_ellipse(-3.4, 12.7, 1.5, 2.0), INK, 0.0, False)  # eyes
    shape(_ellipse(3.4, 12.7, 1.5, 2.0), INK, 0.0, False)
    shape(_ellipse(-3.0, 12.2, 0.45, 0.45), (255, 255, 255), 0.0, False)
    shape(_ellipse(3.8, 12.2, 0.45, 0.45), (255, 255, 255), 0.0, False)
    line([(0.2, 12.4), (1.1, 15.4), (-0.4, 16.0)], 0.4, SKIN_SHADE)  # nose
    line([(-9.0, 12.4), (-8.2, 14.6)], 0.3, SKIN_SHADE)
    line([(9.0, 12.4), (8.2, 14.6)], 0.3, SKIN_SHADE)
    return L


@lru_cache(maxsize=1)
def picture() -> np.ndarray:
    """(H, W, 3) uint8: Khubaib on black (the outside never shows: the mesh follows his outline)."""
    from PySide6 import QtCore, QtGui

    x0, y0, x1, y1 = CANVAS
    w, h = round((x1 - x0) * PX_PER_CM), round((y1 - y0) * PX_PER_CM)
    img = QtGui.QImage(w, h, QtGui.QImage.Format_RGB32)
    img.fill(QtGui.QColor(*INK))
    p = QtGui.QPainter(img)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    p.scale(PX_PER_CM, PX_PER_CM)
    p.translate(-x0, -y0)
    for path, fill, width, _solid in _layers():
        if isinstance(fill, tuple) and fill and fill[0] == "line":
            pen = QtGui.QPen(QtGui.QColor(*fill[1]), width, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap,
                             QtCore.Qt.RoundJoin)
            p.strokePath(path, pen)
            continue
        if fill is not None:
            p.fillPath(path, QtGui.QColor(*fill))
        if width > 0:
            pen = QtGui.QPen(QtGui.QColor(*INK), width, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap, QtCore.Qt.RoundJoin)
            p.strokePath(path, pen)
    p.end()
    img = img.convertToFormat(QtGui.QImage.Format_RGB888)
    a = np.frombuffer(img.constBits(), np.uint8, count=img.sizeInBytes()).reshape(h, img.bytesPerLine())
    return a[:, :w * 3].reshape(h, w, 3).copy()  # a copy: the QImage's memory goes when it does


@lru_cache(maxsize=1)
def outline():
    """His outline (a shapely polygon, in cm, y down): every solid shape with its outline round it."""
    import shapely
    from shapely.geometry import Polygon

    polys = []
    for path, fill, width, solid in _layers():
        if not solid:
            continue
        for poly in path.toFillPolygons():
            pts = [(q.x(), q.y()) for q in poly]
            if len(pts) >= 4:
                g = Polygon(pts).buffer(0)
                if not g.is_empty:
                    polys.append(g.buffer(width / 2.0, quad_segs=6))
    shape = shapely.union_all(polys)
    return shapely.simplify(shape, 0.08)


@lru_cache(maxsize=1)
def _mesh():
    import shapely

    from .outlines import triangulate_polygon

    x0, y0, x1, y1 = CANVAS
    flipped = shapely.transform(outline(), lambda c: np.column_stack([c[:, 0], FEET - c[:, 1]]))  # (x, up) in cm
    parts = list(getattr(flipped, "geoms", [flipped]))
    tris = np.vstack([triangulate_polygon(p) for p in parts if p.area > 1.0])  # counter-clockwise: faces -y (front)
    flat = tris.reshape(-1, 2)
    xy, inverse = np.unique(np.round(flat, 6), axis=0, return_inverse=True)
    faces = inverse.reshape(-1, 3).astype(np.int64)
    vertices = np.column_stack([xy[:, 0] / 100.0, np.zeros(len(xy)), xy[:, 1] / 100.0])
    uv = np.column_stack([(xy[:, 0] - x0) / (x1 - x0), 1.0 - ((FEET - xy[:, 1]) - y0) / (y1 - y0)])
    return vertices, faces, uv


def mesh_part():
    """loaders.MeshPart: his outline as triangles in his own axes (feet on z = 0, facing -y), with his picture."""
    from .loaders import MeshPart

    v, f, uv = _mesh()
    return MeshPart(vertices=v.copy(), faces=f.copy(), uv=uv.copy(), image=picture(), name=NAME)


# =========================================================================== in a design
def figures(prj) -> list:
    """His models in the design (there may be copies)."""
    return [m for m in prj.models if m.source == SOURCE]


def head_point(model) -> np.ndarray:
    """A point just above his head, in world coordinates (where the speech bubble's tail points)."""
    return np.asarray(model.matrix, float) @ np.array([0.0, 0.0, HEAD_TOP + 0.12, 1.0])


def spot_beside(prj) -> tuple:
    """Where he stands when added to a design: front-left of everything in it (by the origin when empty)."""
    lo = None
    for b in prj.buildings:
        x, y, *_ = b.polygon.bounds
        z = float(getattr(b, "base_z", 0.0) or 0.0)
        lo = np.array([x, y, z]) if lo is None else np.minimum(lo, [x, y, z])
    for m in prj.models:
        if m.source == SOURCE:
            continue
        mlo, _ = m.bounds()
        lo = np.asarray(mlo, float) if lo is None else np.minimum(lo, mlo)
    if lo is None:
        return (SPOT[0], SPOT[1], 0.0)
    return (float(lo[0]) - 2.0, float(lo[1]) - 1.0, float(lo[2]))


def add_figure(prj, position=None, undo: bool = True):
    """Put Khubaib in the design at *position* (x, y, z of his feet; default beside everything), as a copy of his
    component, which always faces the camera. One undo step, or none with undo=False (a new design starts with him).
    Returns (group, model)."""
    from .groups import ComponentDef, content_signature
    from .project import ModelObject

    x, y, z = spot_beside(prj) if position is None else (float(c) for c in position)
    axes = np.eye(4)
    axes[:3, 3] = (x, y, z)
    d = next((d for d in prj.definitions if d.attributes.get("type") == KIND and d.content.get("models")), None)
    kept = len(prj._undo)
    if d is not None:
        g = prj.place_component(d.name, axes)
        model = prj.model(g.models[0]) if g.models else None
    else:
        if undo:
            prj.checkpoint()
        model = ModelObject(id=prj._next_model_id(), name=NAME, parts=[mesh_part()], matrix=axes.copy(),
                            layer=prj.current_layer, source=SOURCE)
        prj.models.append(model)
        d = ComponentDef(name=prj.unique_definition_name(NAME), description=DESCRIPTION, face_camera=True,
                         shadows_face_sun=True, attributes={"type": KIND})
        prj.definitions.append(d)
        g = prj._new_group([], [model.id], None, definition=d.name, axes=axes.copy())
        d.content = prj._pack(g.id)
        d.signature = content_signature(d.content)
        prj._after_group_change()
    if not undo:
        del prj._undo[kept:]
    return g, model


# =========================================================================== what he says
def greeting(hour: int | None = None) -> tuple:
    """(title, words) of his hello for a new design; *hour* (0-23) picks good morning / afternoon / evening."""
    if hour is None:
        import datetime

        hour = datetime.datetime.now().hour
    part = "Good morning" if 4 <= hour < 12 else "Good afternoon" if 12 <= hour < 18 else "Good evening"
    return ("Hi! I'm Khubaib 👋",
            f"{part}, and welcome to your new design! Draw on the ground to start your first building. "
            "I'm 1.77 m tall, so you can see how big things are.")


def angle_to_face(matrix, toward) -> float:
    """Radians he turns about his feet to face the point *toward* (seen from above); for tests and pictures."""
    m = np.asarray(matrix, float)
    front = -m[:2, 1]
    want = np.asarray(toward, float)[:2] - m[:2, 3]
    return math.atan2(front[0] * want[1] - front[1] * want[0], float(front @ want))
