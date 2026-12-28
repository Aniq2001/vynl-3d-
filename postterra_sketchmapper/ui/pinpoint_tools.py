"""Live SketchUp-style 3D Inference Pinpoint Dot & Tooltip Badge overlay for MainWindow.

Provides:
* :class:`PinpointDotOverlay` — lightweight, mouse-transparent, anti-aliased Qt overlay widget painted
  directly over the 3D viewport (zero VTK redraws needed on hover, 60 FPS, HiDPI-aware).
* :class:`PinpointTools` — mixin for :class:`MainWindow` (zero method-name collisions; all helpers
  prefixed with ``_pp_`` or ``pinpoint_``) providing cached 3D scene snap extraction, fast vectorized
  VTK screen projection, :meth:`pinpoint_pick_3d`, :meth:`_pp_hover`, and :meth:`_pp_clear`.
"""
from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from ..pinpoint3d import PINPOINT_COLORS, PINPOINT_LABELS, PinpointHit, SceneSnap3D, extract_scene_snap_3d

_PP_HOVER_MODES = frozenset({
    "tape",
    "dimension",
    "line",
    "rect",
    "rrect",
    "poly",
    "circle",
    "curve",
    "arc3",
    "arc_center",
    "pie",
    "protractor",
    "rotatebld",
    "movebld",
    "pushpull",
    "cut",
    "text",
})

_GROUND_OUTLINE_MODES = frozenset({"poly", "rect", "circle", "ngon", "shape"})

_DOT_PAD = 10     # logical px margin around pinpoint marker center
_DOT_RADIUS = 5.0
_GAP_TO_PILL = 11  # logical px from marker center to pill edge
_PILL_PAD_X = 7
_PILL_PAD_Y = 3
_PILL_RADIUS = 5.0


class PinpointDotOverlay(QtWidgets.QWidget):
    """Crisp anti-aliased SketchUp pinpoint dot + floating label pill over the 3D viewport."""

    def __init__(self, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self.setFocusPolicy(Qt.NoFocus)
        self._kind: str = "endpoint"
        self._label: str = "Endpoint"
        self._color: str = PINPOINT_COLORS["endpoint"]
        self._flip_left: bool = False
        self._dot_cx: float = float(_DOT_PAD)
        self._dot_cy: float = 14.0
        self._pill_rect = QtCore.QRectF()
        self._render_state = None
        font = QtGui.QFont(self.font())
        font.setPointSizeF(8.5)
        font.setWeight(QtGui.QFont.DemiBold)
        self._badge_font = font
        self.hide()

    def set_pinpoint(
        self,
        kind: str,
        label: str,
        color: str,
        dot_x: float,
        dot_y: float,
        bounds_rect: QtCore.QRect | None = None,
    ) -> None:
        """Position and show the pinpoint marker + pill badge at *(dot_x, dot_y)* in parent coords."""
        fm = QtGui.QFontMetricsF(self._badge_font)
        text_w = float(fm.horizontalAdvance(label))
        text_h = float(fm.height())
        pill_w = max(28.0, text_w + 2.0 * _PILL_PAD_X)
        pill_h = max(20.0, text_h + 2.0 * _PILL_PAD_Y)

        total_h = int(round(max(2.0 * _DOT_PAD, pill_h + 6.0)))
        cy = total_h * 0.5
        total_w = int(round(_DOT_PAD + _GAP_TO_PILL + pill_w + 6.0))

        flip_left = False
        if bounds_rect is not None and not bounds_rect.isEmpty():
            if (dot_x + _GAP_TO_PILL + pill_w + 6.0) > bounds_rect.right():
                if (dot_x - _GAP_TO_PILL - pill_w - 6.0) >= bounds_rect.left():
                    flip_left = True

        if flip_left:
            pill_x = 3.0
            dot_cx = float(total_w - _DOT_PAD)
        else:
            dot_cx = float(_DOT_PAD)
            pill_x = dot_cx + _GAP_TO_PILL

        pill_y = (total_h - pill_h) * 0.5
        wx = int(round(dot_x - dot_cx))
        wy = int(round(dot_y - cy))

        state = (kind, label, color, flip_left, total_w, total_h)
        if state != self._render_state:
            self._kind = kind
            self._label = label
            self._color = color
            self._flip_left = flip_left
            self._dot_cx = dot_cx
            self._dot_cy = cy
            self._pill_rect = QtCore.QRectF(pill_x, pill_y, pill_w, pill_h)
            self._render_state = state
            self.resize(total_w, total_h)
            self.update()

        if self.x() != wx or self.y() != wy:
            self.move(wx, wy)
        if self.isHidden() or not self.isVisible():
            self.show()
            self.raise_()

    def paintEvent(self, _event) -> None:
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)
        p.setRenderHint(QtGui.QPainter.TextAntialiasing, True)

        accent = QtGui.QColor(self._color)
        if not accent.isValid():
            accent = QtGui.QColor("#22c55e")

        # 1. Floating tooltip pill badge
        pill = self._pill_rect
        shadow_rect = pill.translated(0.0, 1.0)
        p.setPen(Qt.NoPen)
        p.setBrush(QtGui.QColor(0, 0, 0, 68))
        p.drawRoundedRect(shadow_rect, _PILL_RADIUS, _PILL_RADIUS)

        border_col = QtGui.QColor(accent)
        border_col.setAlpha(230)
        p.setBrush(QtGui.QColor(17, 24, 39, 232))
        p.setPen(QtGui.QPen(border_col, 1.25))
        p.drawRoundedRect(pill, _PILL_RADIUS, _PILL_RADIUS)

        p.setFont(self._badge_font)
        p.setPen(QtGui.QColor(255, 255, 255, 248))
        p.drawText(pill, Qt.AlignCenter, self._label)

        # 2. SketchUp-style pinpoint marker centered at (self._dot_cx, self._dot_cy)
        cx, cy = self._dot_cx, self._dot_cy
        r = _DOT_RADIUS
        halo_col = QtGui.QColor(0, 0, 0, 95)
        white_pen = QtGui.QPen(QtGui.QColor(255, 255, 255, 252), 1.8)
        white_pen.setJoinStyle(Qt.RoundJoin)

        if self._kind == "on_edge":
            # Crisp red square (SketchUp On Edge)
            sq = QtCore.QRectF(cx - r, cy - r, 2.0 * r, 2.0 * r)
            p.setPen(Qt.NoPen)
            p.setBrush(halo_col)
            p.drawRoundedRect(sq.adjusted(-1.5, -1.0, 1.5, 2.0), 1.8, 1.8)
            p.setBrush(accent)
            p.setPen(white_pen)
            p.drawRoundedRect(sq, 1.2, 1.2)
        elif self._kind in ("on_face", "guide"):
            # Crisp diamond (SketchUp On Face blue / Guide magenta)
            dr = r + 0.8
            diamond = QtGui.QPolygonF([
                QtCore.QPointF(cx, cy - dr),
                QtCore.QPointF(cx + dr, cy),
                QtCore.QPointF(cx, cy + dr),
                QtCore.QPointF(cx - dr, cy),
            ])
            p.setPen(Qt.NoPen)
            p.setBrush(halo_col)
            p.drawPolygon(diamond.translated(0.0, 1.0))
            p.setBrush(accent)
            p.setPen(white_pen)
            p.drawPolygon(diamond)
        elif self._kind == "intersection":
            # Crisp dark circle with white X cross (SketchUp Intersection)
            p.setPen(Qt.NoPen)
            p.setBrush(halo_col)
            p.drawEllipse(QtCore.QPointF(cx, cy + 0.8), r + 1.5, r + 1.5)
            p.setBrush(accent)
            p.setPen(white_pen)
            p.drawEllipse(QtCore.QPointF(cx, cy), r + 0.4, r + 0.4)
            xpen = QtGui.QPen(QtGui.QColor(255, 255, 255, 245), 1.5, Qt.SolidLine, Qt.RoundCap)
            p.setPen(xpen)
            xr = r * 0.52
            p.drawLine(QtCore.QPointF(cx - xr, cy - xr), QtCore.QPointF(cx + xr, cy + xr))
            p.drawLine(QtCore.QPointF(cx - xr, cy + xr), QtCore.QPointF(cx + xr, cy - xr))
        elif self._kind == "center":
            # Sky-blue circle with crisp white center dot (SketchUp Center)
            p.setPen(Qt.NoPen)
            p.setBrush(halo_col)
            p.drawEllipse(QtCore.QPointF(cx, cy + 0.8), r + 1.5, r + 1.5)
            p.setBrush(accent)
            p.setPen(white_pen)
            p.drawEllipse(QtCore.QPointF(cx, cy), r + 0.3, r + 0.3)
            p.setPen(Qt.NoPen)
            p.setBrush(QtGui.QColor(255, 255, 255, 250))
            p.drawEllipse(QtCore.QPointF(cx, cy), 1.6, 1.6)
        else:
            # Endpoint (green) & Midpoint (cyan): crisp filled circle with white ring
            p.setPen(Qt.NoPen)
            p.setBrush(halo_col)
            p.drawEllipse(QtCore.QPointF(cx, cy + 0.8), r + 1.5, r + 1.5)
            p.setBrush(accent)
            p.setPen(white_pen)
            p.drawEllipse(QtCore.QPointF(cx, cy), r, r)

        p.end()


class PinpointTools:
    """MainWindow mixin for SketchUp 3D Inference Pinpoint Snap & live dot overlay."""

    def _init_pinpoint_tools(self) -> None:
        self._pp_cache: SceneSnap3D | None = None
        self._pp_cache_sig = None
        self._pp_last: PinpointHit | None = None
        self._pp_overlay: PinpointDotOverlay | None = None

    def _pp_invalidate(self) -> None:
        """Invalidate the cached 3D scene snap geometry so it rebuilds on next hover/pick."""
        self._pp_cache = None
        self._pp_cache_sig = None

    def _pp_scene_sig(self, hb: set, hm: set):
        """Cheap immutable signature of visible buildings, models, and guides for cache invalidation."""
        prj = getattr(self, "project", None)
        if prj is None:
            return None
        b_sig = []
        for b in getattr(prj, "buildings", ()) or ():
            if b.id in hb:
                continue
            solid = getattr(b, "solid", None)
            roof = getattr(b, "roof", None)
            rsolid = getattr(roof, "solid", None) if roof is not None else None
            bounds = tuple(round(float(v), 4) for v in b.polygon.bounds) if getattr(b, "polygon", None) is not None else ()
            b_sig.append((
                int(b.id),
                round(float(getattr(b, "base_z", 0.0)), 4),
                round(float(getattr(b, "roof_z", 0.0)), 4),
                None if getattr(b, "top_z", None) is None else round(float(b.top_z), 4),
                bounds,
                id(solid),
                len(solid.vertices) if solid is not None else 0,
                len(solid.faces) if solid is not None else 0,
                id(roof),
                id(rsolid),
                len(rsolid.vertices) if rsolid is not None else 0,
            ))
        m_sig = []
        for m in getattr(prj, "models", ()) or ():
            if m.id in hm:
                continue
            m_sig.append((
                int(m.id),
                m.matrix.tobytes() if hasattr(m, "matrix") else b"",
                len(getattr(m, "parts", ()) or ()),
            ))
        g_sig = []
        for g in getattr(prj, "guides", ()) or ():
            if not isinstance(g, dict):
                continue
            if g.get("p3") is not None and g.get("u3") is not None:
                p_vals = tuple(round(float(v), 4) for v in np.asarray(g["p3"], float).ravel()[:3])
                u_vals = tuple(round(float(v), 4) for v in np.asarray(g["u3"], float).ravel()[:3])
                g_sig.append(("3d", p_vals, u_vals))
            else:
                p_vals = tuple(round(float(v), 4) for v in np.asarray(g["p"], float).ravel()[:2])
                u_vals = tuple(round(float(v), 4) for v in np.asarray(g["u"], float).ravel()[:2])
                g_sig.append(("2d", p_vals, u_vals, round(float(g.get("z", 0.0)), 4)))
        gp_sig = tuple(
            tuple(round(float(v), 4) for v in np.asarray(q, float).ravel()[:3])
            for q in (getattr(prj, "guide_points", ()) or ())
        )
        return (tuple(b_sig), tuple(m_sig), tuple(g_sig), gp_sig, frozenset(hb), frozenset(hm))

    _pp_left_out = frozenset()  # buildings whose own points are no target now: the one being dragged
    _pp_left_out_models = frozenset()  # the same for models

    def _pp_scene_snap(self) -> SceneSnap3D:
        """Return cached :class:`SceneSnap3D`, lazily rebuilding whenever visible geometry changes."""
        prj = getattr(self, "project", None)
        if prj is None:
            return SceneSnap3D()
        if hasattr(self, "_hidden_now"):
            hb, hm = self._hidden_now()
        else:
            hb = set(getattr(self, "hidden_ids", ()))
            hm = set(getattr(self, "hidden_models", ()))
        hb, hm = set(hb) | self._pp_left_out, set(hm) | self._pp_left_out_models
        sig = self._pp_scene_sig(hb, hm)
        if getattr(self, "_pp_cache", None) is not None and sig == getattr(self, "_pp_cache_sig", None):
            return self._pp_cache
        snap = extract_scene_snap_3d(prj, hidden_bids=hb, hidden_mids=hm)
        self._pp_cache = snap
        self._pp_cache_sig = sig
        return snap

    def _pp_scene_near(self, x, y, reach: float = 11.0) -> SceneSnap3D:
        """The scene for a point of the view: detailed models under the mouse with their real corners and edges, the
        others without their boxes' (model_snap.near_scene)."""
        from ..model_snap import near_scene

        scene = self._pp_scene_snap()
        if not scene.detailed:
            return scene
        try:
            ren = self._renderer_at(x, y) if hasattr(self, "_renderer_at") else self.plotter.renderer
            return near_scene(scene, self.project, self._pp_make_projector(ren), (x, y), reach,
                              self.__dict__.setdefault("_pp_near_kept", {}))
        except Exception:  # noqa: BLE001 (the boxes, as before, rather than no snapping)
            return scene

    def _pp_make_projector(self, ren):
        """Return a fast vectorized ``world_to_screen(pts_Nx3) -> (xy_Nx2, front_N)`` for VTK renderer *ren*."""
        if ren is None:
            return None
        try:
            cam = ren.GetActiveCamera()
            rw = ren.GetRenderWindow()
            if cam is None or rw is None:
                return None
            sw, sh = rw.GetSize()
            if sw <= 0 or sh <= 0:
                return None
            m = cam.GetCompositeProjectionTransformMatrix(ren.GetTiledAspectRatio(), -1, 1)
            mat = np.array([[m.GetElement(i, j) for j in range(4)] for i in range(4)], dtype=np.float64)
            vx0, vy0, vx1, vy1 = ren.GetViewport()
            vw = float(vx1 - vx0)
            vh = float(vy1 - vy0)
            sw_f = float(sw)
            sh_f = float(sh)
            vx0_f = float(vx0)
            vy0_f = float(vy0)

            def _project(pts):
                arr = np.atleast_2d(np.asarray(pts, dtype=np.float64))
                n = len(arr)
                if n == 0:
                    return np.zeros((0, 2), dtype=np.float64), np.zeros(0, dtype=bool)
                hom = np.empty((n, 4), dtype=np.float64)
                hom[:, :3] = arr
                hom[:, 3] = 1.0
                clip = hom @ mat.T
                w = clip[:, 3]
                front = np.isfinite(w) & (w > 1e-9)
                safe_w = np.where(front, w, 1.0)
                ndc_x = clip[:, 0] / safe_w
                ndc_y = clip[:, 1] / safe_w
                sx = (vx0_f + (ndc_x + 1.0) * 0.5 * vw) * sw_f
                sy = (vy0_f + (ndc_y + 1.0) * 0.5 * vh) * sh_f
                return np.column_stack([sx, sy]), front

            return _project
        except Exception:
            # Fallback to single-point VTK WorldToDisplay if renderer is mocked
            def _fallback(pts):
                arr = np.atleast_2d(np.asarray(pts, dtype=np.float64))
                out = np.empty((len(arr), 2), dtype=np.float64)
                front = np.ones(len(arr), dtype=bool)
                for i, pt in enumerate(arr):
                    ren.SetWorldPoint(float(pt[0]), float(pt[1]), float(pt[2]), 1.0)
                    ren.WorldToDisplay()
                    dx, dy, dz = ren.GetDisplayPoint()
                    out[i, 0] = dx
                    out[i, 1] = dy
                    front[i] = bool(np.isfinite(dx) and np.isfinite(dy) and dz <= 1.0)
                return out, front

            return _fallback

    def _pp_display_to_parent(self, dx: float, dy: float, ren):
        """Convert VTK display pixel *(dx, dy)* to logical Qt coords in the overlay parent & bounds rect."""
        plotter = getattr(self, "plotter", None)
        interactor = getattr(plotter, "interactor", None) if plotter is not None else None
        if interactor is None or ren is None:
            return None, None
        rw = ren.GetRenderWindow()
        if rw is None:
            return None, None
        win_w, win_h = rw.GetSize()
        w_log = max(1, int(interactor.width()))
        h_log = max(1, int(interactor.height()))
        if win_w <= 0 or win_h <= 0:
            dpr = max(1.0, float(interactor.devicePixelRatioF() or 1.0))
            sx, sy = dpr, dpr
            win_h = int(round(h_log * sy))
        else:
            sx = float(win_w) / float(w_log)
            sy = float(win_h) / float(h_log)
        lx = float(dx) / max(sx, 1e-6)
        ly = float(win_h - dy) / max(sy, 1e-6)
        if lx < -4.0 or lx > w_log + 4.0 or ly < -4.0 or ly > h_log + 4.0:
            return None, None

        overlay = self._pp_ensure_overlay()
        if overlay is None:
            return None, None
        parent = overlay.parentWidget()
        if parent is not None and parent is interactor.parentWidget():
            geom = interactor.geometry()
            return (lx + geom.left(), ly + geom.top()), geom
        return (lx, ly), interactor.rect()

    def _pp_ensure_overlay(self) -> PinpointDotOverlay | None:
        overlay = getattr(self, "_pp_overlay", None)
        if overlay is not None:
            return overlay
        plotter = getattr(self, "plotter", None)
        interactor = getattr(plotter, "interactor", None) if plotter is not None else None
        host = None
        if isinstance(interactor, QtWidgets.QWidget):
            host = interactor.parentWidget() or interactor
        elif isinstance(self, QtWidgets.QWidget):
            host = self
        if host is None:
            return None
        overlay = PinpointDotOverlay(host)
        self._pp_overlay = overlay
        return overlay

    def _pp_show_hit(self, hit: PinpointHit | None, ren=None) -> None:
        """Update and display the live pinpoint dot + pill badge at *hit*'s 3D world position."""
        if hit is None:
            overlay = getattr(self, "_pp_overlay", None)
            if overlay is not None and not overlay.isHidden():
                overlay.hide()
            return
        if ren is None:
            plotter = getattr(self, "plotter", None)
            ren = getattr(plotter, "renderer", None) if plotter is not None else None
        proj = self._pp_make_projector(ren)
        if proj is None:
            return
        xy, front = proj(np.asarray(hit.point, dtype=np.float64).reshape(1, 3))
        if not len(front) or not bool(front[0]) or not np.all(np.isfinite(xy[0])):
            overlay = getattr(self, "_pp_overlay", None)
            if overlay is not None and not overlay.isHidden():
                overlay.hide()
            return
        pos, bounds = self._pp_display_to_parent(float(xy[0, 0]), float(xy[0, 1]), ren)
        if pos is None:
            overlay = getattr(self, "_pp_overlay", None)
            if overlay is not None and not overlay.isHidden():
                overlay.hide()
            return
        overlay = self._pp_ensure_overlay()
        if overlay is not None:
            label = hit.label or PINPOINT_LABELS.get(hit.kind, hit.kind)
            color = hit.color or PINPOINT_COLORS.get(hit.kind, "#22c55e")
            overlay.set_pinpoint(hit.kind, label, color, pos[0], pos[1], bounds)

    def _pp_tool_active(self) -> bool:
        """True when the active tool benefits from live 3D inference pinpoint dots."""
        mode = getattr(self, "click_mode", None)
        if mode in _PP_HOVER_MODES:
            return True
        fn = getattr(self, "is_placing_image", None)
        if callable(fn) and fn():
            return True
        fn2 = getattr(self, "_imgplace_active", None)
        if callable(fn2) and fn2():
            return True
        return False

    def pinpoint_pick_3d(
        self,
        x,
        y,
        *,
        base=None,
        hit=None,
        allow_face: bool = True,
        px_tol: float = 11.0,
        show: bool = True,
    ) -> PinpointHit | None:
        """Resolve SketchUp 3D pinpoint snap at VTK display coordinate *(x, y)* and optionally show dot overlay."""
        if not getattr(self, "osnap_on", True):
            self._pp_last = None
            if show:
                self._pp_show_hit(None)
            return None

        try:
            ren = self._renderer_at(x, y) if hasattr(self, "_renderer_at") else getattr(self.plotter, "renderer", None)
            ray_o, ray_d = self._display_ray(x, y)
        except Exception:
            self._pp_last = None
            if show:
                self._pp_show_hit(None)
            return None

        # Match capture radius in VTK render-window (physical) pixels so logical tolerance stays crisp on HiDPI
        dpr = 1.0
        plotter = getattr(self, "plotter", None)
        interactor = getattr(plotter, "interactor", None) if plotter is not None else None
        if interactor is not None:
            w_log = int(interactor.width())
            rw = ren.GetRenderWindow() if ren is not None else None
            win_w = int(rw.GetSize()[0]) if rw is not None else 0
            if w_log > 0 and win_w > 0:
                dpr = max(1.0, float(win_w) / float(w_log))
            else:
                dpr = max(1.0, float(interactor.devicePixelRatioF() or 1.0))

        from ..pinpoint3d import find_pinpoint_3d

        snap = self._pp_scene_near(x, y, float(px_tol) * dpr)
        projector = self._pp_make_projector(ren)
        res = find_pinpoint_3d(
            ray_o,
            ray_d,
            snap,
            world_to_screen=projector,
            cursor_xy=(float(x), float(y)),
            hit_point=hit,
            px_tol=float(px_tol) * dpr,
            base_point=base,
            allow_face=allow_face,
        )
        self._pp_last = res
        if show:
            self._pp_show_hit(res, ren=ren)
        return res

    def _pp_hover(self, x, y) -> PinpointHit | None:
        """Update the live 3D pinpoint dot on mouse hover for active drawing/measuring/editing tools."""
        if (
            not getattr(self, "osnap_on", True)
            or not self._pp_tool_active()
            or getattr(self, "_drag", None) is not None
            or getattr(self, "is_presenting", False)
        ):
            self._pp_clear()
            return None

        mode = getattr(self, "click_mode", None)
        ask = getattr(self, "_ask", None)
        wants_ground_point = ask is not None and getattr(ask, "kind", None) in ("point", "points", "angle")
        in_ground_outline = mode in _GROUND_OUTLINE_MODES and getattr(self, "_face_draw", None) is None
        ground_infer_active = (
            getattr(self, "_infer_result", None) is not None
            or getattr(self, "_snap_hit", None) is not None
            or getattr(self, "_axis_hit", None) is not None
        )
        if (in_ground_outline or wants_ground_point) and ground_infer_active:
            self._pp_clear()
            return None

        hit_pos = None
        in_plan = bool(hasattr(self, "_in_plan") and self._in_plan(x, y))
        if not in_plan and hasattr(self, "_pick"):
            actors = list(getattr(self, "model_actors", ()) or ())
            objs = getattr(self, "model_objs", None)
            is_ground = getattr(self, "_is_ground_model", None)
            prj = getattr(self, "project", None)
            if callable(is_ground) and prj is not None and objs and len(objs) == len(actors):
                # Flat ground photos and map plates act as ground, not 3D building faces
                actors = [
                    a for a, o in zip(actors, objs)
                    if getattr(o, "model_id", None) is None or not is_ground(prj.model(o.model_id))
                ]
            if mode == "tape":
                st_actors = getattr(self, "sticker_actors", None)
                if isinstance(st_actors, dict) and st_actors:
                    actors = actors + list(st_actors.values())
            if actors:
                try:
                    picked = self._pick(x, y, actors)
                    if picked is not None:
                        hit_pos = picked[2]
                except Exception:
                    hit_pos = None

        if mode == "line" and getattr(self, "_face_draw", None) is None and hit_pos is None and ground_infer_active:
            self._pp_clear()
            return None

        base = None
        if mode == "tape":
            base = getattr(self, "_tape_start", None)
        elif getattr(self, "_draw_pts", None):
            pts = self._draw_pts
            if len(pts):
                base = pts[-1]

        return self.pinpoint_pick_3d(x, y, base=base, hit=hit_pos, allow_face=not in_ground_outline, show=True)

    def _pp_clear(self) -> None:
        """Hide the live pinpoint dot overlay immediately and clear last hit state."""
        self._pp_last = None
        overlay = getattr(self, "_pp_overlay", None)
        if overlay is not None and not overlay.isHidden():
            overlay.hide()
