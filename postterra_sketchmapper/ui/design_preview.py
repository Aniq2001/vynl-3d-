"""The design preview: a small card of glass beside the Designs panel that shows the chosen design in 3D while its
sizes, Turn and Scale are set (the user: "make new small window for user preview the design when edit the
scaling").

It opens when a tile is clicked, follows the design on show in the panel (another kind, a search), and closes with
the panel or with its own ×. Each change of a size, the Scale or Real textures draws it again at once, exactly as
it will go in (designs.scaled gives both the sizes and the model scale). Drag on it to turn it round, the wheel
zooms, a double-click puts the front view back. Khubaib (1.77 m) stands beside a model, a door or a ready building
for scale, on a grid of 1 m squares.

The picture is made off the screen by a small VTK render window of its own (a few ms a frame; the 3D view is never
touched) with a clear background, so the card's glass shows round the design. Without OpenGL off the screen the
flat tile drawing (designs_panel.mesh_image) stands in.

:func:`scene_parts` is plain geometry (no Qt): what the card draws for a design, in its own axes."""
from __future__ import annotations

import math

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import designs as ds
from ..loaders import MeshPart
from . import theme as th

CARD_W, CARD_H = 272, 268  # px: the card (the picture takes what the title and the sizes leave)
RADIUS = 18
FIGURE_GAP = 0.6  # m between Khubaib and the design
EL_RANGE = (-10.0, 85.0)  # degrees the view can look from (a little from below .. nearly straight down)
FRONT = (-32.0, 20.0)  # (azimuth, elevation) of the front view: front left and a little above, like the tiles
ZOOM_RANGE = (0.35, 4.0)


# =========================================================================== what is drawn (plain geometry)
def _part(V, F, colour, name="", textured=False, role="plaster", tile=None, image=None) -> MeshPart:
    """A MeshPart in *colour*, or (*textured*) with a picture tiled flat over it: *image* with *tile* (w, h) metres,
    else the design materials' *role* surface in that colour."""
    V, F = np.asarray(V, float), np.asarray(F, np.int64)
    if not textured or not len(F):
        return MeshPart(vertices=V, faces=F, color=tuple(int(c) for c in colour[:3]), name=name)
    from .. import design_materials as dm

    if image is None:
        image, _n, tile = dm.material(role, colour)
    V2, F2, uv = dm.tiled_uv(V, F, *tile)
    mean = tuple(int(c) for c in np.asarray(image)[..., :3].reshape(-1, 3).mean(axis=0))
    return MeshPart(vertices=V2, faces=F2, uv=uv, image=image, color=mean, name=name)


def _scaled_parts(parts, s: float) -> list:
    if abs(s - 1.0) < 1e-12:
        return list(parts)
    out = []
    for p in parts:
        q = MeshPart(vertices=np.asarray(p.vertices, float) * s, faces=p.faces, uv=p.uv, image=p.image,
                     color=p.color, name=p.name)
        out.append(q)
    return out


def _model_parts(key, v, textured) -> list:
    parts = ds.build(key, v)
    if textured:
        from .. import design_materials as dm

        parts = dm.textured(parts)
    return parts


def _bounds(parts) -> tuple:
    V = np.vstack([np.asarray(p.vertices, float) for p in parts if len(p.vertices)])
    return V.min(axis=0), V.max(axis=0)


def _site_parts(key, v, textured) -> list:
    """A ready building as it is built (design_buildings.place_building): its faces, cut openings, roof, wall
    design, and the models of its doors, windows and the rest."""
    from .. import design_buildings as db

    p = db.plan(key, v)
    s = ds.roof_solid(p.footprint, p.roof, p.roof_values, 0.0, p.height)
    openings = [(k, a, vv) for k, vv, a in p.openings]
    s, skipped = ds.cut_openings(s, openings)
    V, F, faces = s.triangles()
    up = s.roof_faces()[faces]
    wall_img = ds.wall_material(p.walls) if p.walls else None
    wall_colour = (tuple(int(c) for c in wall_img[0].reshape(-1, 3).mean(axis=0)) if wall_img is not None
                   else (226, 220, 206))
    flat = p.roof in (None, "roof_parapet")
    out = []
    if wall_img is not None and textured:
        out.append(_part(V, F[~up], wall_colour, "walls", True, image=wall_img[0], tile=wall_img[1:]))
    else:
        out.append(_part(V, F[~up], wall_colour, "walls", textured, role="plaster"))
    if textured:
        roof = db._roof_texture(p.roof)
        out.append(_part(V, F[up], db.ROOF_FLAT if flat else db.ROOF_TILE, "roof", True, image=roof.image,
                         tile=(roof.tile_w, roof.tile_h)))
    else:
        out.append(_part(V, F[up], db.ROOF_FLAT if flat else db.ROOF_TILE, "roof"))
    gone = {id(x) for x in skipped}
    built = {}
    for k, a, vv in [o for o in openings if id(o) not in gone] + [(k, a, vv) for k, vv, a in p.extras]:
        sig = (k, ds.values_text(vv))
        if sig not in built:
            built[sig] = _model_parts(k, vv, textured)
        for part in built[sig]:
            out.append(MeshPart(vertices=np.asarray(part.vertices, float) @ a[:3, :3].T + a[:3, 3],
                                faces=part.faces, uv=part.uv, image=part.image, color=part.color, name=part.name))
    return out


def _roof_parts(key, v, textured) -> list:
    """A roof on a small block (a spire on a tower), as its tile shows it."""
    from shapely.geometry import box

    from .. import design_buildings as db
    from ..solid import Solid

    poly = box(-3.0, 0.0, 3.0, 6.0) if key == "roof_spire" else box(-5.0, 0.0, 5.0, 6.0)
    if key == "roof_parapet":
        s = Solid.from_prism(poly, 0.0, 4.0)
        s = s.offset_face(s.face_at((0.0, 3.0, 4.0), (0, 0, 1)), v["thick"])
        s = s.push_pull(s.face_at((0.0, v["thick"] + 0.01, 4.0), (0, 0, 1)), v["parapet"])
    else:
        s = Solid.from_roof(poly, 0.0, ds.roof_facets(poly, key, v, 4.0))
    V, F, faces = s.triangles()
    up = s.roof_faces()[faces]
    out = [_part(V, F[~up], (226, 220, 206), "walls", textured, role="plaster")]
    if textured:
        roof = db._roof_texture(key)
        out.append(_part(V, F[up], (205, 92, 60), "roof", True, image=roof.image, tile=(roof.tile_w, roof.tile_h)))
    else:
        out.append(_part(V, F[up], (205, 92, 60), "roof"))
    return out


def _material_parts(key) -> list:
    """A piece of wall 4 m long and 3 m high in the wall design, always in its real texture (it IS a texture)."""
    img, tw, tht = ds.wall_material(key)
    V, F = ds.block(-2.0, 0.0, 0.0, 2.0, 0.3, 3.0)
    return [_part(V, F, (200, 200, 200), "walls", True, image=img, tile=(tw, tht))]


def figure_part(x: float, y: float) -> MeshPart | None:
    """Khubaib (1.77 m) with his feet at (x, y, 0), facing the front (-y); None when his picture can't be had."""
    try:
        from .. import khubaib as kb

        p = kb.mesh_part()
    except Exception:  # no figure: the design alone
        return None
    return MeshPart(vertices=np.asarray(p.vertices, float) + (x, y, 0.0), faces=p.faces, uv=p.uv, image=p.image,
                    color=p.color, name="Khubaib")


def scene_parts(key: str, values=None, scale: float = 1.0, textured: bool = True, figure: bool = True) -> tuple:
    """(parts, grid) to draw for design *key* at these sizes and *scale*, in its own axes (its front faces -y, the
    ground is z = 0): the design as it will go in (designs.scaled) with what it goes on (a piece of wall round a
    door or window, a wall behind a balcony, a block under a roof), Khubaib beside it (*figure*), and the area of
    ground to draw a grid on, (x0, y0, x1, y1), or None."""
    d = ds.design(key)
    v, s = ds.scaled(key, values, scale)
    figure_at = None
    grid = None
    if d.place == "ground":
        parts = _scaled_parts(_model_parts(key, v, textured), s)
        lo, hi = _bounds(parts)
        figure_at = (lo[0] - FIGURE_GAP - 0.3, lo[1] + 0.3)
    elif d.place == "facade":
        parts = _scaled_parts(_model_parts(key, v, textured), s)
        lo, hi = _bounds(parts)
        W, F = ds.block(lo[0] - 0.4, 0.0, min(lo[2], 0.0) - 0.6, hi[0] + 0.4, 0.3, max(hi[2], 0.0) + 0.4)
        parts.append(_part(W, F, (214, 208, 196), "wall", textured, role="plaster"))
    elif d.place == "wall":
        from .designs_panel import _wall_around

        parts = _model_parts(key, v, textured)
        for p in _wall_around(key, v).parts("wall"):
            parts.append(_part(p.vertices, p.faces, p.color, p.name, textured, role="plaster"))
        if key == "window_shop":  # the shop window sits 0.3 m up, as on a wall
            parts = [MeshPart(vertices=np.asarray(p.vertices, float) + (0.0, 0.0, 0.3), faces=p.faces, uv=p.uv,
                              image=p.image, color=p.color, name=p.name) for p in parts]
        if d.category == "Doors":
            lo, hi = _bounds(parts)
            figure_at = (lo[0] - FIGURE_GAP - 0.3, -0.5)
            grid = (lo[0] - 1.5, -2.0, hi[0] + 0.5, 0.0)
    elif d.place == "site":
        parts = _site_parts(key, v, textured)
        lo, hi = _bounds(parts)
        figure_at = (lo[0] - FIGURE_GAP - 0.3, lo[1] - 0.8)
    elif d.place == "roof":
        parts = _roof_parts(key, v, textured)
    else:
        parts = _material_parts(key)
        figure_at = (-2.0 - FIGURE_GAP - 0.3, -0.4)
    parts = [p for p in parts if len(p.faces)]
    if figure and figure_at is not None:
        him = figure_part(*figure_at)
        if him is not None:
            parts.append(him)
    if d.place in ("ground", "site") or (d.place == "material"):
        lo, hi = _bounds(parts)
        grid = (lo[0] - 1.0, lo[1] - 1.0, hi[0] + 1.0, hi[1] + 1.0)
    return parts, grid


def size_caption(key: str, values=None, scale: float = 1.0) -> str:
    """The design's metre sizes as it goes in at *scale* ("1.8 × 4.5 m at 150 %"), or what it goes on."""
    d = ds.design(key)
    v, s = ds.scaled(key, values, scale)
    sizes = [round(v[p.key] * s, 3) for p in d.params if p.unit == "m" and not p.extra]  # (not a rail's size)
    if d.place == "roof":
        text = "On the building you click: " + (f"{v['pitch']:g}° pitch" if "pitch" in v else
                                                  ", ".join(f"{p.label.lower()} {v[p.key]:g}{p.unit and ' ' + p.unit}"
                                                            for p in d.params))
        return text
    if d.place == "material":
        return "On the walls of the building you click"
    text = " × ".join(f"{x:g}" for x in sizes) + " m" if sizes else d.name
    if abs(scale - 1.0) > 1e-9 and d.place in ("ground", "facade", "wall", "site"):
        text += f" · {float(scale) * 100:.0f} %"
    return text


def merged(parts) -> list:
    """*parts* joined into one part per picture (or plain colour): a ready building's hundreds of window and door
    pieces draw as a handful of meshes (one VTK actor each took a ready apartment's preview to 5 s a change)."""
    groups = {}
    for p in parts:
        if not len(p.faces):
            continue
        textured = p.image is not None and p.uv is not None
        key = ("image", id(p.image), p.name == "Khubaib") if textured else ("colour", tuple(p.color or (200,) * 3))
        groups.setdefault(key, []).append(p)
    out = []
    for key, same in groups.items():
        if len(same) == 1:
            out.append(same[0])
            continue
        V, F, UV, base = [], [], [], 0
        for p in same:
            V.append(np.asarray(p.vertices, float))
            F.append(np.asarray(p.faces, np.int64) + base)
            if key[0] == "image":
                UV.append(np.asarray(p.uv, float))
            base += len(p.vertices)
        first = same[0]
        out.append(MeshPart(vertices=np.vstack(V), faces=np.vstack(F), uv=np.vstack(UV) if UV else None,
                            image=first.image if UV else None, color=first.color, name=first.name))
    return out


def grid_lines(area) -> np.ndarray | None:
    """(n, 2, 3) segments of a grid over *area* (x0, y0, x1, y1) on z = 0: 1 m squares, 5 m on a big area."""
    if area is None:
        return None
    x0, y0, x1, y1 = (float(a) for a in area)
    step = 1.0 if max(x1 - x0, y1 - y0) <= 40 else 5.0
    x0, y0 = math.floor(x0 / step) * step, math.floor(y0 / step) * step
    x1, y1 = math.ceil(x1 / step) * step, math.ceil(y1 / step) * step
    xs, ys = np.arange(x0, x1 + 1e-9, step), np.arange(y0, y1 + 1e-9, step)
    seg = [((x, y0, 0.0), (x, y1, 0.0)) for x in xs] + [((x0, y, 0.0), (x1, y, 0.0)) for y in ys]
    return np.asarray(seg, float)


# =========================================================================== the picture (off the screen)
def _rgb(value, fallback=(150, 150, 150)) -> tuple:
    c = QtGui.QColor(str(value))
    return (c.red(), c.green(), c.blue()) if c.isValid() else fallback


class PreviewRenderer:
    """A small VTK render window off the screen that draws the preview's scene with a clear background."""

    def __init__(self):
        self._pl = None
        self.failed = False  # no OpenGL off the screen: the card falls back to the flat drawing
        self._size = (0, 0)
        self.renders = 0

    def _plotter(self, w: int, h: int):
        if self.failed:
            return None
        if self._pl is None:
            try:
                import pyvista as pv

                from ..sky_lighting import apply_neutral_lightkit

                pl = pv.Plotter(off_screen=True, window_size=(max(16, w), max(16, h)))
                apply_neutral_lightkit(pl)
                try:
                    pl.enable_anti_aliasing("msaa")
                except Exception:  # no multi-sampling: plain edges
                    pass
                pl.set_background((0, 0, 0))  # clear black: the edges come out premultiplied
                self._pl = pl
                self._size = (w, h)
            except Exception:
                self.failed = True
                return None
        elif (w, h) != self._size:
            self._pl.window_size = (max(16, w), max(16, h))
            self._size = (w, h)
        return self._pl

    def set_scene(self, parts, grid, grid_colour, w: int, h: int) -> bool:
        """Put *parts* (and *grid* segments) in the window, in place of what was there."""
        pl = self._plotter(w, h)
        if pl is None:
            return False
        import pyvista as pv

        from . import graphics

        pl.clear_actors()
        textures = {}
        for p in merged(parts):
            mesh = pv.PolyData.from_regular_faces(np.asarray(p.vertices, float), np.asarray(p.faces, np.int64))
            common = dict(ambient=0.3, diffuse=0.8, reset_camera=False, smooth_shading=False)
            if p.image is not None and p.uv is not None:
                mesh.active_texture_coordinates = np.asarray(p.uv, np.float32)
                tex = textures.get(id(p.image))
                if tex is None:
                    tex = pv.Texture(np.ascontiguousarray(graphics.fit_texture(np.asarray(p.image))))
                    tex.repeat = p.name != "Khubaib"
                    tex.interpolate = True
                    textures[id(p.image)] = tex
                actor = pl.add_mesh(mesh, texture=tex, color="white", **common)
                if p.name == "Khubaib":  # as drawn: no shading on his picture
                    prop = actor.GetProperty()
                    prop.SetAmbient(1.0), prop.SetDiffuse(0.0), prop.SetSpecular(0.0)
            else:
                pl.add_mesh(mesh, color=tuple(c / 255.0 for c in (p.color or (200, 200, 200))), **common)
        if grid is not None and len(grid):
            pts = grid.reshape(-1, 3)
            cells = np.column_stack([np.full(len(grid), 2), np.arange(0, len(pts), 2), np.arange(1, len(pts), 2)])
            lines = pv.PolyData(pts, lines=cells.ravel())
            pl.add_mesh(lines, color=tuple(c / 255.0 for c in grid_colour), line_width=1.0, reset_camera=False,
                        lighting=False)
        return True

    def picture(self, w: int, h: int, centre, radius: float, az: float, el: float, zoom: float) -> QtGui.QImage:
        """The scene seen from (*az*, *el*) degrees round *centre*, fitted so a sphere of *radius* fills the picture
        (*zoom* times closer), as a premultiplied RGBA picture (clear round the design)."""
        pl = self._plotter(w, h)
        if pl is None:
            return QtGui.QImage()
        cam = pl.camera
        cam.SetViewAngle(30.0)
        a, e = math.radians(az), math.radians(el)
        look = np.array([math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), -math.sin(e)])  # where the eye looks
        fov = math.radians(30.0) * min(1.0, w / max(1.0, h))  # the narrower way decides what fits
        dist = max(radius, 1e-3) / math.sin(fov / 2) * 1.02 / max(zoom, 1e-3)
        c = np.asarray(centre, float)
        cam.SetFocalPoint(*c)
        cam.SetPosition(*(c - look * dist))
        cam.SetViewUp(0.0, 0.0, 1.0)
        pl.renderer.ResetCameraClippingRange()
        pl.render()  # (a screenshot alone gives the last frame back)
        img = pl.screenshot(transparent_background=True, return_img=True)
        self.renders += 1
        img = np.array(img, np.uint8, copy=True)
        # line edges come with less alpha than colour, which no premultiplied picture can hold (speckles): clamp
        np.minimum(img[..., :3], img[..., 3:4], out=img[..., :3])
        q = QtGui.QImage(img.data, img.shape[1], img.shape[0], img.shape[1] * 4,
                         QtGui.QImage.Format_RGBA8888_Premultiplied)
        return q.copy()

    def close(self):
        if self._pl is not None:
            try:
                self._pl.close()
            except Exception:  # already gone with the app
                pass
        self._pl = None
        self._size = (0, 0)


# =========================================================================== the card
class _Picture(QtWidgets.QWidget):
    """The 3D picture: drag to turn it round, the wheel zooms, a double-click gives the front view back."""

    def __init__(self, card: "DesignPreview"):
        super().__init__(card)
        self._card = card
        self._drag = None
        self.setObjectName("DesignPreviewPicture")
        self.setCursor(Qt.OpenHandCursor)
        self.setMouseTracking(False)
        self.setToolTip("Drag to turn it round · wheel to zoom · double-click for the front view")
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)

    def paintEvent(self, e):
        img = self._card.image
        p = QtGui.QPainter(self)
        try:
            p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
            if img is not None and not img.isNull():
                dpr = img.devicePixelRatio() or 1.0
                w, h = img.width() / dpr, img.height() / dpr
                p.drawImage(QtCore.QRectF((self.width() - w) / 2, (self.height() - h) / 2, w, h), img)
            note = self._card.note
            if note:
                p.setPen(QtGui.QColor(th.palette().get("muted", "#888888")))
                p.drawText(self.rect().adjusted(8, 8, -8, -8), Qt.AlignCenter | Qt.TextWordWrap, note)
        finally:
            p.end()

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._drag = (e.position(), self._card.az, self._card.el)
            self.setCursor(Qt.ClosedHandCursor)
        e.accept()

    def mouseMoveEvent(self, e):
        if self._drag is None:
            return
        start, az, el = self._drag
        d = e.position() - start
        self._card.turn_to(az - d.x() * 0.6, el + d.y() * 0.4)
        e.accept()

    def mouseReleaseEvent(self, e):
        self._drag = None
        self.setCursor(Qt.OpenHandCursor)
        e.accept()

    def mouseDoubleClickEvent(self, e):
        self._card.front_view()
        e.accept()

    def wheelEvent(self, e):
        notches = e.angleDelta().y() / 120.0
        if notches:
            self._card.zoom_by(1.15 ** notches)
        e.accept()


class DesignPreview(QtWidgets.QWidget):
    """The preview card (see the module text). The window places it beside the panel and paints its glass."""

    closed = QtCore.Signal()  # its × was clicked
    RADIUS = RADIUS

    def __init__(self, host: QtWidgets.QWidget):
        super().__init__(host)
        self.setObjectName("DesignPreview")
        self.setProperty("floatPanel", True)  # its glass gets the theme's snow or petals, as the side cards do
        self.setAttribute(Qt.WA_NoMousePropagation)  # clicks on it never reach the 3D view under it
        self.az, self.el = FRONT
        self.zoom = 1.0
        self.image: QtGui.QImage | None = None
        self.note = ""
        self.key = None
        self._spec = None  # (key, values, scale, textured) on show
        self._scene_spec = None  # what the render window holds
        self._scenes = {}  # spec -> (parts, grid) of the last few designs and sizes shown
        self._fit = (np.zeros(3), 1.0)  # (centre, radius) of the scene
        self.renderer = PreviewRenderer()
        self._fallback = None  # (tris, colours) for the flat drawing when there is no render window
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 10)
        lay.setSpacing(2)
        head = QtWidgets.QHBoxLayout()
        head.setContentsMargins(4, 0, 0, 0)
        head.setSpacing(4)
        self.title = QtWidgets.QLabel("Preview")
        self.title.setObjectName("FloatTitle")
        self.close_btn = QtWidgets.QToolButton()
        self.close_btn.setObjectName("FloatClose")
        self.close_btn.setToolTip("Close the preview (a click on a design opens it again)")
        self.close_btn.setCursor(Qt.PointingHandCursor)
        self.close_btn.setAutoRaise(True)
        self.close_btn.clicked.connect(self._close_clicked)
        head.addWidget(self.title, 1)
        head.addWidget(self.close_btn)
        lay.addLayout(head)
        self.picture = _Picture(self)
        lay.addWidget(self.picture, 1)
        self.caption = QtWidgets.QLabel()
        self.caption.setObjectName("DesignPreviewSize")
        self.caption.setAlignment(Qt.AlignCenter)
        self.caption.setWordWrap(True)
        lay.addWidget(self.caption)
        self.hint = QtWidgets.QLabel("Drag to turn it · wheel to zoom")
        self.hint.setObjectName("DesignPreviewHint")
        self.hint.setProperty("muted", True)
        self.hint.setAlignment(Qt.AlignCenter)
        lay.addWidget(self.hint)
        self.resize(CARD_W, CARD_H)
        # changes come in bursts (a slider drag, typing): the design is built again once they pause for a moment
        self._build_timer = QtCore.QTimer(self, singleShot=True, interval=40, timeout=self._build)
        self._draw_queued = False
        # the render window is let go when the card has been hidden for a while (made again when it comes back)
        self._release_timer = QtCore.QTimer(self, singleShot=True, interval=60_000, timeout=self.release)
        app = QtWidgets.QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self.release)
        self.hide()

    # ------------------------------------------------------------------ what it shows
    def show_design(self, key: str, values=None, scale: float = 1.0, textured: bool = True):
        """Show design *key* at these sizes, *scale* and look (drawn again once the changes pause)."""
        spec = (key, tuple(sorted((values or {}).items())), round(float(scale), 4), bool(textured))
        if spec == self._spec and self.image is not None:
            return
        new_design = self._spec is None or self._spec[0] != key
        self._spec = spec
        d = ds.design(key)
        self.key = key
        self.title.setText(f"Preview · {d.name}")
        self.caption.setText(size_caption(key, values, scale))
        if new_design:
            self.zoom = 1.0
            self._build()  # a new design shows at once
        else:
            self._build_timer.start()

    def _build(self):
        self._build_timer.stop()
        if self._spec is None:
            return
        key, values, scale, textured = self._spec
        made = self._scenes.pop(self._spec, None)
        if made is None:
            try:
                made = scene_parts(key, dict(values), scale, textured)
            except Exception as e:  # sizes it can't be built at: say so, keep the card
                self.note = f"Can't draw it at these sizes: {e}"
                self.image = None
                self.picture.update()
                return
        self._scenes[self._spec] = made  # the last few, newest last: back to one of them is at once
        while len(self._scenes) > 6:
            self._scenes.pop(next(iter(self._scenes)))
        parts, grid = made
        self.note = ""
        lo, hi = _bounds(parts)
        self._fit = ((lo + hi) / 2, float(np.linalg.norm(hi - lo)) / 2)
        self._scene = (parts, grid_lines(grid))
        self._scene_spec = None  # the render window needs the new scene
        self._fallback = None
        if self.isVisible():  # (a hidden card is drawn when it is shown, at its real size)
            self.draw()

    def _grid_colour(self) -> tuple:
        pal = th.palette()
        a, b = _rgb(pal.get("muted")), _rgb(pal.get("line"), (200, 200, 200))
        return tuple((x + y) // 2 for x, y in zip(a, b))

    def draw(self):
        """Make the picture now (the scene, the view, the size of the card)."""
        self._draw_queued = False
        if self._spec is None or not hasattr(self, "_scene"):
            return
        dpr = self.devicePixelRatioF() or 1.0
        w, h = max(16, int(self.picture.width() * dpr)), max(16, int(self.picture.height() * dpr))
        parts, grid = self._scene
        spec = (self._spec, self._grid_colour())
        if self._scene_spec != spec and not self.renderer.failed:
            if self.renderer.set_scene(parts, grid, spec[1], w, h):
                self._scene_spec = spec
        centre, radius = self._fit
        if not self.renderer.failed:
            img = self.renderer.picture(w, h, centre, radius, self.az, self.el, self.zoom)
        else:
            img = self._flat_picture(parts, min(w, h))
        img.setDevicePixelRatio(dpr)
        self.image = img
        self.picture.update()

    def _flat_picture(self, parts, side: int) -> QtGui.QImage:
        """The tile drawing, for a PC with no OpenGL off the screen (it turns round, but has no textures)."""
        from .designs_panel import mesh_image

        if self._fallback is None:
            tris = np.concatenate([np.asarray(p.vertices, float)[np.asarray(p.faces, np.int64)] for p in parts])
            cols = np.concatenate([np.tile(np.asarray(p.color or (200, 200, 200), float), (len(p.faces), 1))
                                   for p in parts])
            self._fallback = (tris, cols)
        img = mesh_image(*self._fallback, max(16, side // 2), 2.0, self.az)
        return img

    def draw_soon(self):
        if not self._draw_queued:
            self._draw_queued = True
            QtCore.QTimer.singleShot(0, self, self.draw)

    # ------------------------------------------------------------------ the view
    def turn_to(self, az: float, el: float):
        self.az = (az + 180.0) % 360.0 - 180.0
        self.el = min(EL_RANGE[1], max(EL_RANGE[0], el))
        self.draw_soon()

    def zoom_by(self, factor: float):
        self.zoom = min(ZOOM_RANGE[1], max(ZOOM_RANGE[0], self.zoom * float(factor)))
        self.draw_soon()

    def front_view(self):
        self.az, self.el = FRONT
        self.zoom = 1.0
        self.draw_soon()

    # ------------------------------------------------------------------ showing, hiding
    def _close_clicked(self):
        self.hide()
        self.closed.emit()

    def showEvent(self, e):
        super().showEvent(e)
        self._release_timer.stop()

    def hideEvent(self, e):
        super().hideEvent(e)
        self._release_timer.start()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self.isVisible():
            self.draw_soon()

    def changeEvent(self, e):
        super().changeEvent(e)
        if e.type() in (QtCore.QEvent.StyleChange, QtCore.QEvent.PaletteChange) and self.isVisible():
            self.draw_soon()  # a new theme: the grid's colour

    def release(self):
        """Let go of the render window (it is made again when the card next draws)."""
        self.renderer.close()
        self._scene_spec = None
