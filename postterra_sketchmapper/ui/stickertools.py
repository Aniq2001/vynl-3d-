"""Stickers once they are placed (a mixin for the main window).

* **Select one again at any time.** In Select a click on a sticker picks it, and lets go of the buildings (so Delete
  takes the sticker, not its building); a click on anything else lets the sticker go. The Stickers page's **Done**
  button (or Esc) ends placing; the sticker placed last stays selected with its grips.
* **Move it freely.** Press on any sticker in Select and drag: it slides along its wall or roof with the point pressed
  kept under the mouse, and over an edge onto the next wall or the roof of the same building or model. The Move
  sticker tool (J) does the same. One undo step a drag; type a distance next to make it exact.
* **Scale it freely.** The selected sticker shows grips: the 4 corners scale it and keep its shape (Shift: stretch,
  as when Keep proportions is off), the 4 side grips stretch it one way; the opposite corner or side stays put (Ctrl:
  the middle stays). The handle above turns it. Then type a size: 2 (metres: the side pulled, or the width), 2,1
  (width, height), 2x or /2. One undo step.
* **Stickers in scene** (a tray panel): every placed sticker with its picture, name, building and wall. A click selects
  it and turns the 3D view to it; rename, Zoom to and Delete there. It follows undo, redo and opening a file.
"""
from __future__ import annotations

import math
import re

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import cad
from ..handles import (GRIP_SIGNS, ROTATE, grip_centre, grip_resize, rotation_from_point, sticker_handles,
                       sticker_side_handles)
from ..walls import ROOF as ON_ROOF
from ..walls import building_walls, sticker_wall

PRESS_PX = 4  # the mouse moves this far (pixels) before a press on a sticker becomes a move
SAME_DIR = 0.98  # cosine: two faces this close in direction are the same way round
ON_PLANE_M = 0.05  # metres: a point this close to the sticker's plane is on its wall
GRAZING = 0.03  # a ray this flat to the sticker's plane would throw it far away: wait for a better angle
ICON_PX = 40

_FACTOR = re.compile(r"^\s*(?:(?:[x×*]\s*([0-9]*\.?[0-9]+))|(?:([0-9]*\.?[0-9]+)\s*[x×])|(?:/\s*([0-9]*\.?[0-9]+)))\s*$",
                     re.IGNORECASE)
_PAIR = re.compile(r"^\s*([^,;x×]+?)\s*[,;x×]\s*([^,;x×]+?)\s*$", re.IGNORECASE)


# ---------------------------------------------------------------------------------------------- pure helpers
def sticker_where(prj, st) -> str:
    """The building (or model) and wall a sticker is on: "Shop A · south wall", "Building #2 · roof"."""
    b = prj.building(st.building_id) if st.building_id is not None else None
    if b is not None:
        where = b.name or f"Building #{b.id}"
        walls = building_walls(b.polygon)
        k = sticker_wall(walls, st.center, st.normal)
        if k == ON_ROOF:
            return where + " · roof"
        return where + (f" · {walls[k].name.lower()}" if k is not None else "")
    m = prj.model(st.model_id) if st.model_id is not None else None
    if m is not None:
        return m.name or f"Model #{m.id}"
    return "On the scan / mesh"


def parse_sticker_size(text: str, width: float, height: float, grip=None, keep_aspect: bool = True):
    """(width, height) typed after a grip drag: "2" (metres: the side the grip pulls; a corner sets the width and,
    with *keep_aspect*, the height follows), "2,1" or "2x1" (width, height), "2x" / "x2" (twice as big), "/2"
    (half). Lengths may carry units ("150cm"). Raises cad.CadInputError (a ValueError) for anything else."""
    t = (text or "").strip()
    m = _FACTOR.match(t)
    if m:
        n = float(m.group(3) or m.group(1) or m.group(2))
        f = (1.0 / n if n > 0 else 0.0) if m.group(3) else n
        if not f > 0:
            raise cad.CadInputError("Type a size above 0, like 2, 2,1 or 2x")
        return width * f, height * f
    m = _PAIR.match(t)
    if m:
        w, h = cad.parse_length(m.group(1)), cad.parse_length(m.group(2))
        if not (w > 0 and h > 0):
            raise cad.CadInputError("Type a size above 0, like 2,1")
        return w, h
    v = cad.parse_length(t)
    if not v > 0:
        raise cad.CadInputError("Type a size above 0, like 2, 2,1 or 2x")
    signs = GRIP_SIGNS[grip] if grip is not None and 0 <= grip < len(GRIP_SIGNS) else None
    if signs is not None and signs[0] and not signs[1]:
        return v, height  # a left or right side: the width
    if signs is not None and signs[1] and not signs[0]:
        return width, v  # the top or bottom: the height
    return v, (height * v / width if keep_aspect and width > 0 else height)


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def _ray_plane(o, ray, point, normal, grazing: float = 1e-6):
    """Where the ray from *o* along *ray* meets the plane through *point* facing *normal* (None: behind, or too flat)."""
    n = _unit(normal)
    r = _unit(ray)
    denom = float(r @ n)
    if abs(denom) < grazing:
        return None
    t = float((np.asarray(point, float) - np.asarray(o, float)) @ n) / denom
    return None if t <= 0 else np.asarray(o, float) + t * r


def _same_dir(a, b) -> bool:
    return a is not None and b is not None and float(_unit(a) @ _unit(b)) > SAME_DIR


def _wrap_angle(a: float) -> float:
    a = (float(a) + 180.0) % 360.0 - 180.0
    return 180.0 if a <= -180.0 else a


class StickerTools:
    """Mixed into MainWindow (see the module docstring)."""

    # ------------------------------------------------------------------ selecting
    def _unselect_sticker(self):
        """A click in Select on anything but a sticker lets the selected sticker go (its grips go too)."""
        if self.placed_list.currentRow() >= 0:
            self.placed_list.setCurrentRow(-1)

    def _sticker_index(self, st) -> int:
        return next((i for i, s in enumerate(self.project.stickers) if s is st), -1)

    # ------------------------------------------------------------------ Done placing
    def _sticker_done_button(self, layout):
        """The Stickers page's Done button: shown while a sticker is being placed (each click places one more)."""
        b = QtWidgets.QPushButton("✓  Done placing stickers")
        b.setObjectName("StickerDone")
        b.setProperty("primary", True)
        b.setMinimumHeight(34)
        b.setCursor(Qt.PointingHandCursor)
        b.setToolTip("Stop placing (Esc). Then click any sticker to select it again: drag it to move it, pull its "
                     "grips to resize it")
        b.clicked.connect(self.done_placing_stickers)
        b.setVisible(False)
        layout.addWidget(b)
        self.sticker_done_btn = b
        return b

    def done_placing_stickers(self):
        """Done: back to Select; the sticker placed last stays selected with its grips."""
        self.set_mode("select")
        st = self.current_sticker()
        self.statusBar().showMessage(
            (f"Done · '{st.name}' is selected: drag it to move it, pull a corner to resize it" if st is not None
             else "Done") + " · click any sticker to select it again (Stickers in scene lists them all)")

    def _sticker_mode_changed(self, mode):
        """gui.set_mode: the Done button shows while placing; the combined Stickers workflow opens in the Scene panel."""
        b = getattr(self, "sticker_done_btn", None)
        if b is not None:
            b.setVisible(mode == "place")
        if mode == "place" and hasattr(self, "show_sticker_workflow"):
            self.show_sticker_workflow()

    # ------------------------------------------------------------------ grips of the selected sticker
    def _handle_points(self, st):
        """The 4 corners and the rotate handle of *st*."""
        return sticker_handles(st.center, st.normal, st.width, st.height, st.rotation)

    def _grip_points(self, st) -> list:
        """Every grip by its number: 0-3 the corners, 4 the rotate handle, 5-8 the middles of the sides."""
        corners, rot = self._handle_points(st)
        sides = sticker_side_handles(st.center, st.normal, st.width, st.height, st.rotation)
        return [*corners, rot, *sides]

    def _clear_handles(self):
        for a in self._handle_props:
            self.plotter.renderer.RemoveViewProp(a)
        self._handle_props = []
        self._handles_key = None

    def render_handles(self, render=True):
        """Outline, corner and side grips and the rotate handle of the selected sticker, in the main 3D view, while the
        Select tool is on; nothing otherwise. Redrawn only when the sticker, the tool or the theme changed."""
        import pyvista as pv

        from .. import _vtk as vtk
        from ..gui import lines_mesh
        from . import theme as th

        st = self.current_sticker()
        key = None
        if st is not None and self.click_mode == "select" and id(st) in self.sticker_actors:
            key = (id(st), *np.round(st.center, 4), *np.round(st.normal, 4), round(st.width, 4),
                   round(st.height, 4), round(st.rotation, 3), self.theme_name)
        if key == self._handles_key:
            return
        self._clear_handles()
        self._handles_key = key
        if key is not None:
            # screen overlays at world positions: never hidden by the wall or the sticker, same size at any zoom
            grips = self._grip_points(st)
            corners, rot = np.array(grips[:4]), grips[ROTATE]
            top = (corners[2] + corners[3]) / 2
            accent = QtGui.QColor(th.palette(self.theme_name)["accent"]).getRgbF()[:3]
            pts = pv.PolyData(np.array(grips, float))
            outline = lines_mesh([np.vstack([corners, corners[:1]]), np.array([top, rot])])
            for layer, (poly, rgb, size) in enumerate(((outline, accent, 1), (pts, accent, 13), (pts, (1, 1, 1), 8))):
                where = vtk.vtkCoordinate()
                where.SetCoordinateSystemToWorld()
                mapper = vtk.vtkPolyDataMapper2D()
                mapper.SetInputData(poly)
                mapper.SetTransformCoordinate(where)
                a = vtk.vtkActor2D()
                a.SetMapper(mapper)
                a.SetLayerNumber(layer)
                prop = a.GetProperty()
                prop.SetColor(*rgb)
                prop.SetPointSize(size)
                prop.SetLineWidth(2)
                self.plotter.renderer.AddViewProp(a)
                self._handle_props.append(a)
        if render:
            self.plotter.render()

    def _grips_on_screen(self, st):
        from ..gui import _world_to_display

        return [np.array(_world_to_display(self.plotter, p), float) for p in self._grip_points(st)]

    def _handle_at(self, x, y):
        """The grip of the selected sticker under display point (x, y): 0-3 a corner, 4 the rotate handle, 5-8 a side;
        None when none is within a few pixels. Screen distance, no picking. A side grip on a side shorter than a few
        grips on screen is left out, so a small sticker can still be pressed in its middle and moved."""
        from ..gui import HANDLE_PICK_PX

        st = self.current_sticker()
        if st is None or self._handles_key is None or self._view_at(x, y) is not self.main_view:
            return None
        tol = HANDLE_PICK_PX * self.plotter.interactor.devicePixelRatioF()
        pts = self._grips_on_screen(st)
        sides = {5: (0, 1), 6: (1, 2), 7: (2, 3), 8: (3, 0)}
        best = None
        for i, p in enumerate(pts):
            if i in sides:
                a, b = sides[i]
                if float(np.linalg.norm(pts[a] - pts[b])) < 2.5 * tol:
                    continue
            dist = math.hypot(p[0] - x, p[1] - y)
            if dist <= tol and (best is None or dist < best[0]):
                best = (dist, i)
        return None if best is None else best[1]

    def _handle_cursor(self, x, y):
        """The mouse pointer over a grip shows which way it pulls; over the selected sticker, that it moves."""
        i = self._handle_at(x, y)
        it = self.plotter.interactor
        if i is None:
            st = self.current_sticker()
            over = st is not None and self._view_at(x, y) is self.main_view and self._sticker_at(x, y) is st
            if over:
                if it.cursor().shape() != Qt.SizeAllCursor:
                    it.setCursor(Qt.SizeAllCursor)
            elif it.cursor().shape() in (Qt.SizeAllCursor, Qt.SizeHorCursor, Qt.SizeVerCursor, Qt.SizeBDiagCursor,
                                         Qt.SizeFDiagCursor, Qt.PointingHandCursor):
                it.unsetCursor()
            return
        if i == ROTATE:
            it.setCursor(Qt.PointingHandCursor)
            return
        pts = self._grips_on_screen(self.current_sticker())
        mid = (pts[0] + pts[2]) / 2
        d = pts[i] - mid  # display y grows upwards
        a = math.degrees(math.atan2(d[1], d[0])) % 180.0
        shape = (Qt.SizeHorCursor if a < 22.5 or a >= 157.5 else Qt.SizeBDiagCursor if a < 67.5
                 else Qt.SizeVerCursor if a < 112.5 else Qt.SizeFDiagCursor)
        it.setCursor(shape)

    # ------------------------------------------------------------------ pressing on a sticker (Select)
    def _sticker_movable(self, st) -> bool:
        """Not on a building shut inside a closed group, nor on a locked layer."""
        if st.building_id is not None and hasattr(self, "_editable") and not self._editable(st.building_id):
            return False
        locked = self.project.locked_items() if hasattr(self.project, "locked_items") else (set(), set())
        return st.building_id not in set(locked[0]) and st.model_id not in set(locked[1])

    def _begin_select_drag(self, x, y):
        """Select tool: a press on a grip of the selected sticker resizes or turns it; a press on any sticker (a facade
        picture only when it is the selected one) moves it once the mouse moves; a press that never moves is a click,
        which selects it."""
        if self._view_at(x, y) is not self.main_view or self._in_plan(x, y) or getattr(self, "is_presenting", False):
            return False
        st = self.current_sticker()
        if st is not None:
            i = self._handle_at(x, y)
            if i is not None:
                self._drag = {"kind": "handle", "st": st, "handle": i, "press": (x, y), "started": False,
                              "base": (np.array(st.center, float), _unit(st.normal), float(st.width),
                                       float(st.height), float(st.rotation))}
                return True
        hit = self._sticker_at(x, y)
        if hit is None or (hit is not st and getattr(hit, "backdrop", False)):
            return False
        if not self._sticker_movable(hit):
            return False
        self._drag = {"kind": "sticker", "st": hit, "press": (x, y), "started": False}
        self._sticker_grab(self._drag, x, y)
        return True

    def _begin_sticker_drag(self, x, y):
        """The Move sticker tool: a press on a sticker moves it (the point pressed stays under the mouse); a press on a
        wall or roof brings the selected sticker there."""
        st = self._sticker_at(x, y)
        if st is not None:
            if not self._sticker_movable(st):
                self.statusBar().showMessage("That sticker is on a locked layer or inside a closed group")
                return False
            self._select_sticker(st)
            self.project.checkpoint()
            self._drag = {"kind": "sticker", "st": st}
            self._sticker_grab(self._drag, x, y)
            return True
        st = self.current_sticker()
        hit = None if st is None else self._sticker_face_hit(x, y)
        if hit is None:
            return False
        self.project.checkpoint()
        self._drag = {"kind": "sticker", "st": st}
        self._sticker_grab(self._drag, x, y)
        self._drag["offset"] = np.zeros(3)
        self._sticker_onto(st, hit)  # straight to where the press was
        self._drag["face0"] = _unit(st.normal)
        self._render_sticker(st)
        return True

    def _sticker_grab(self, d, x, y):
        """What a move needs from the press: the point pressed on the sticker's plane (it stays under the mouse), the
        face under the mouse (a sticker wrapped round a corner, pressed on the corner's other side, still slides
        along its own wall) and where it started (a typed distance and Undo)."""
        st = d["st"]
        c, n = np.array(st.center, float), _unit(st.normal)
        o, ray = self._display_ray(x, y)
        q = _ray_plane(o, ray, c, n)
        d["offset"] = (q - c) if q is not None else np.zeros(3)
        hit = self._sticker_face_hit(x, y)
        d["face0"] = None if hit is None else hit["normal"]
        d["owner"] = (st.building_id, st.model_id)
        d["start"] = (c, n, bool(st.two_sided))

    def _sticker_face_hit(self, x, y):
        """{"pos", "normal" (towards the camera), "two_sided", "bid", "mid"} of the wall, roof or model under the
        mouse in the 3D view, or None."""
        if self._in_plan(x, y):
            return None
        hit = self._model_hit(x, y)
        if hit is None:
            return None
        pos, n = np.asarray(hit["pos"], float), _unit(hit["normal"])
        cam = np.array(self._renderer_at(x, y).GetActiveCamera().GetPosition(), float)
        two_sided = False
        if float(n @ (cam - pos)) < 0:  # an inside-out face
            n, two_sided = -n, True
        return {"pos": pos, "normal": n, "two_sided": two_sided, "bid": hit.get("bid"), "mid": hit.get("mid")}

    @staticmethod
    def _same_owner(owner, hit) -> bool:
        bid, mid = owner
        if bid is not None:
            return hit.get("bid") == bid
        if mid is not None:
            return hit.get("mid") == mid
        return hit.get("bid") is None and hit.get("mid") is None  # the scan / mesh

    def _sticker_onto(self, st, hit) -> bool:
        """Put *st* centred at a hit (another face): False (and left as it was) when nothing would show there."""
        return self._sticker_try(st, center=hit["pos"], normal=hit["normal"], two_sided=hit["two_sided"])

    def _sticker_try(self, st, **changes) -> bool:
        """update_sticker without a checkpoint; back as it was when the sticker would find nothing to stick to."""
        old = {k: (np.array(getattr(st, k), float) if k in ("center", "normal") else getattr(st, k))
               for k in ("center", "normal", "two_sided", "width", "height", "rotation")}
        try:
            self.project.update_sticker(st, checkpoint=False, **changes)
            if st.decal is not None and len(st.decal.faces):
                return True
        except Exception:  # noqa: BLE001 - a bad spot for the sticker: it stays where it was
            pass
        try:
            self.project.update_sticker(st, checkpoint=False, **old)
        except Exception:  # noqa: BLE001
            pass
        return False

    # ------------------------------------------------------------------ dragging
    def _sticker_drag_update(self, x, y):
        """gui._drag_update for a sticker move ("sticker") or a grip ("handle")."""
        d = self._drag
        if not d.get("started", True):
            px, py = d["press"]
            if abs(x - px) + abs(y - py) <= PRESS_PX:
                return
            self.project.checkpoint()  # one undo step for the whole drag
            d["started"] = True
            if d["st"] is not self.current_sticker() or self._has_selection():
                self._select_sticker(d["st"], only=True)
        if d["kind"] == "handle":
            return self._drag_handle_to(x, y)
        return self._drag_sticker_to(x, y)

    def _drag_sticker_to(self, x, y):
        """Slide the sticker under the mouse: along its own wall or roof (the point pressed stays under the mouse),
        and over an edge onto another face of the same building or model when the mouse goes there."""
        d = self._drag
        st = d["st"]
        if "offset" not in d:
            d.update(offset=np.zeros(3), face0=None, owner=(st.building_id, st.model_id),
                     start=(np.array(st.center, float), _unit(st.normal), bool(st.two_sided)))
        c, n = np.array(st.center, float), _unit(st.normal)
        hit = self._sticker_face_hit(x, y)
        moved = False
        if (hit is not None and self._same_owner(d["owner"], hit) and not _same_dir(hit["normal"], n)
                and not _same_dir(hit["normal"], d.get("face0"))):
            moved = self._sticker_onto(st, hit)  # the next wall, or the roof
            if moved:
                d["offset"], d["face0"] = np.zeros(3), _unit(hit["normal"])
        if not moved:
            o, ray = self._display_ray(x, y)
            q = _ray_plane(o, ray, c, n, GRAZING)
            if q is None:
                return
            moved = self._sticker_try(st, center=q - d["offset"], normal=n, two_sided=st.two_sided)
        if moved:
            self._render_sticker(st)
            self.statusBar().showMessage(f"Moving '{st.name}' · {sticker_where(self.project, st)} · let go to "
                                         "place it, then type a distance to make it exact")

    def _sticker_keys(self) -> tuple[bool, bool]:
        """(Shift, Ctrl) held during a grip drag."""
        shift = self._shift_held() if hasattr(self, "_shift_held") else False
        try:
            ctrl = bool(self.plotter.iren.interactor.GetControlKey())
        except AttributeError:
            ctrl = False
        return bool(shift), ctrl

    def _drag_handle_to(self, x, y):
        """A grip pulled: a corner scales the sticker (Shift stretches), a side stretches it one way, the opposite
        corner or side stays put (Ctrl: the middle); the top handle turns it."""
        d = self._drag
        st = d["st"]
        if "base" not in d:
            d["base"] = (np.array(st.center, float), _unit(st.normal), float(st.width), float(st.height),
                         float(st.rotation))
        c0, n, w0, h0, rot = d["base"]
        o, ray = self._display_ray(x, y)
        point = _ray_plane(o, ray, c0, n)  # where the mouse meets the sticker's plane
        if point is None:
            return
        if d["handle"] == ROTATE:
            changes = {"rotation": rotation_from_point(st.center, n, point)}
        else:
            shift, ctrl = self._sticker_keys()
            keep = self.s_lock.isChecked() != shift  # Shift: the other way round from Keep proportions
            centre, w, h = grip_resize(c0, n, rot, w0, h0, d["handle"], point, keep_aspect=keep, about_centre=ctrl)
            d["keep"], d["about_centre"] = keep, ctrl
            changes = {"center": centre, "width": w, "height": h}
        if not self._sticker_try(st, **changes):
            return
        for wdg, val in ((self.s_w, st.width), (self.s_h, st.height), (self.s_rot, st.rotation),
                         (self.s_rot_slider, int(round(st.rotation)))):
            self._sync_pair(wdg, val)
        self._sync_paste_preview()  # a corner dragged: the paste preview shows the new size
        self._render_sticker(st)
        if d["handle"] == ROTATE:
            self.statusBar().showMessage(f"Turned {st.rotation:.0f}° · type an angle to make it exact")
        else:
            self.statusBar().showMessage(f"{st.width:.2f} × {st.height:.2f} m · Shift: "
                                         f"{'keep the shape' if not d['keep'] else 'stretch'} · Ctrl: about the middle"
                                         " · then type a size: 2, 2,1 or 2x")

    def _sticker_drag_end(self, d):
        """gui._end_drag for a sticker move or grip: a press that never moved is a click (it selects the sticker);
        otherwise the move or resize is done (one undo step) and a number typed next makes it exact."""
        if not d.get("started", True):
            if d["kind"] == "sticker":
                x, y = d["press"]
                try:
                    ctrl = bool(self.plotter.iren.interactor.GetControlKey())
                except AttributeError:
                    ctrl = False
                QtCore.QTimer.singleShot(0, self, lambda: self.click_at(x, y, ctrl))
            return
        st = d["st"]
        if d["kind"] == "handle":
            if d["handle"] == ROTATE:
                msg, prompt = f"Sticker turned to {st.rotation:.0f}°", "Type the exact angle (°)"
            else:
                msg, prompt = (f"Sticker resized to {st.width:.2f} × {st.height:.2f} m",
                               "Type the size: 2 (m), 2,1 (width,height) or 2x")
        else:
            start_c, start_n = d.get("start", (np.array(st.center, float), _unit(st.normal), False))[:2]
            d["moved"] = np.array(st.center, float) - start_c
            d["one_face"] = _same_dir(st.normal, start_n)
            msg, prompt = (f"Sticker moved {float(np.linalg.norm(d['moved'])):.2f} m · {sticker_where(self.project, st)}",
                           "Type the exact distance (m)")
        self._last_drag = d  # a number typed next makes it exact (sketchtools._typed_after_drag)
        self._last_drag_undo = len(self.project._undo)
        if hasattr(self, "cmd_bar"):
            self.cmd_bar.set_prompt(prompt)
        self.statusBar().showMessage(msg + " (Ctrl+Z to undo)")
        self._refresh_placed_list(select=self._sticker_index(st))  # its size in the list, the panels follow
        self._stickers_changed()
        self.plotter.render()

    # ------------------------------------------------------------------ typed after a drag
    def _sticker_typed(self, d, text) -> bool:
        """sketchtools._typed_after_drag: an exact distance after a move, a size after a grip, an angle after a turn.
        False when the text is not a number (it goes on to the command line)."""
        st = d["st"]
        if self._sticker_index(st) < 0:
            return False
        try:
            if d["kind"] == "sticker":
                value = cad.parse_length(text)
                moved = d.get("moved")
                if moved is None or float(np.linalg.norm(moved)) < 1e-9 or not d.get("one_face", True):
                    self.cmd_bar.log("A typed distance needs a move along one wall or roof")
                    return True
                start_c, start_n, two = d["start"]
                if not self._sticker_try(st, center=start_c + _unit(moved) * value, normal=start_n, two_sided=two):
                    self.cmd_bar.log(f"Nothing to stick to {value:.2f} m that way")
                    return True
                msg = f"Sticker moved exactly {value:.2f} m"
            elif d["handle"] == ROTATE:
                value = cad.parse_angle(text)
                self._sticker_try(st, rotation=_wrap_angle(value))
                msg = f"Sticker turned to exactly {st.rotation:.1f}°"
            else:
                c0, n, w0, h0, rot = d["base"]
                w, h = parse_sticker_size(text, w0, h0, d["handle"], d.get("keep", True))
                centre = grip_centre(c0, n, rot, w0, h0, d["handle"], w, h, d.get("about_centre", False))
                if not self._sticker_try(st, center=centre, width=w, height=h):
                    self.cmd_bar.log("That size finds nothing to stick to")
                    return True
                msg = f"Sticker resized to exactly {st.width:.2f} × {st.height:.2f} m"
        except cad.CadInputError:
            return False
        for wdg, val in ((self.s_w, st.width), (self.s_h, st.height), (self.s_rot, st.rotation),
                         (self.s_rot_slider, int(round(st.rotation)))):
            self._sync_pair(wdg, val)
        self._render_sticker(st)
        self._last_drag_undo = len(self.project._undo)  # more numbers can follow, each replacing the last
        self._refresh_placed_list(select=self._sticker_index(st))
        self._stickers_changed()
        self.cmd_bar.log(msg)
        self.statusBar().showMessage(msg + " (Ctrl+Z to undo)")
        self.plotter.render()
        return True

    # ------------------------------------------------------------------ zoom to one sticker
    def zoom_to_sticker(self, st) -> bool:
        """Turn the main 3D view to face the sticker, a little from above, close enough to fill most of the view."""
        if st is None or self._sticker_index(st) < 0:
            return False
        cam = self._main_camera()
        c, n = np.array(st.center, float), _unit(st.normal)
        size = max(float(st.width), float(st.height), 0.5)
        look = _unit(n + np.array([0.0, 0.0, 0.35])) if abs(n[2]) < 0.7 else n
        if cam.GetParallelProjection():
            cam.SetParallelScale(size * 0.85)
            dist = max(size * 4.0, 5.0)
        else:
            dist = max(size * 0.8 / math.tan(math.radians(cam.GetViewAngle() / 2.0)), 2.0)
        cam.SetFocalPoint(*c)
        cam.SetPosition(*(c + look * dist))
        cam.SetViewUp(*((0.0, 0.0, 1.0) if abs(look[2]) < 0.95 else (0.0, 1.0, 0.0)))
        self.main_view.renderer.ResetCameraClippingRange()
        self.plotter.render()
        return True

    # ------------------------------------------------------------------ the Stickers in scene panel
    def _tray_stickers(self, lay):
        top = QtWidgets.QHBoxLayout()
        self.stk_count = QtWidgets.QLabel()
        self.stk_count.setProperty("muted", True)
        add = QtWidgets.QPushButton("Add stickers…")
        add.setToolTip("Open Stickers in the Scene panel: pick a sticker, then click walls and roofs to place it")
        add.clicked.connect(lambda: self.go_to_step(2))
        top.addWidget(self.stk_count, 1)
        top.addWidget(add)
        lay.addLayout(top)
        self.stk_find = QtWidgets.QLineEdit()
        self.stk_find.setPlaceholderText("Find a sticker (name, building or wall)")
        self.stk_find.setClearButtonEnabled(True)
        self.stk_find.textChanged.connect(lambda *_: self._refill_stickers())
        lay.addWidget(self.stk_find)
        self.stk_list = QtWidgets.QListWidget()
        self.stk_list.setObjectName("StickersInScene")
        self.stk_list.setIconSize(QtCore.QSize(ICON_PX, ICON_PX))
        self.stk_list.setMinimumHeight(180)
        self.stk_list.setWordWrap(True)
        self.stk_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.stk_list.customContextMenuRequested.connect(self._stk_menu)
        self.stk_list.itemClicked.connect(self._stk_chosen)
        self.stk_list.currentItemChanged.connect(lambda item, _old: self._stk_chosen(item))  # arrow keys
        self.stk_list.itemDoubleClicked.connect(lambda item: self._stk_ask_rename(self._stk_sticker(item)))
        self._stk_key_filter = _StickerListKeys(self)
        self.stk_list.installEventFilter(self._stk_key_filter)
        lay.addWidget(self.stk_list, 1)
        self.stk_empty = QtWidgets.QLabel("No stickers yet. Pick one on the Stickers tab in the Scene panel "
                                          "(Add stickers…) and click a wall or roof to place it.")
        self.stk_empty.setWordWrap(True)
        self.stk_empty.setProperty("muted", True)
        lay.addWidget(self.stk_empty)
        form = QtWidgets.QFormLayout()
        self.stk_name = QtWidgets.QLineEdit()
        self.stk_name.setPlaceholderText("Click a sticker first")
        self.stk_name.setToolTip("Rename the selected sticker (Enter; F2 in the list)")
        self.stk_name.editingFinished.connect(self._stk_rename_from_box)
        form.addRow("Name", self.stk_name)
        lay.addLayout(form)
        row = QtWidgets.QHBoxLayout()
        self.stk_zoom_btn = QtWidgets.QPushButton("Zoom to")
        self.stk_zoom_btn.clicked.connect(lambda: self.zoom_to_sticker(self.current_sticker()))
        self.stk_delete_btn = QtWidgets.QPushButton("Delete")
        self.stk_delete_btn.setToolTip("Delete the selected sticker (Delete)")
        self.stk_delete_btn.clicked.connect(self._stk_delete_current)
        row.addWidget(self.stk_zoom_btn)
        row.addWidget(self.stk_delete_btn)
        lay.addLayout(row)
        note = QtWidgets.QLabel("Click one to select it and see it. In the 3D view drag it to move it; pull a corner "
                                "to resize it (Shift stretches), a side grip to stretch it.")
        note.setWordWrap(True)
        note.setProperty("muted", True)
        lay.addWidget(note)
        self._stk_rows_key = None
        self._stk_icons = {}

    def _stickers_signature(self):
        """tray._panel_signature("stickers"): what the list shows (not the exact spot, so a drag doesn't rebuild it
        on every frame; the wall changes with the direction the sticker faces)."""
        prj = self.project
        rows = tuple((id(st), st.name, st.building_id, st.model_id, round(float(st.width), 2),
                      round(float(st.height), 2), *(round(float(v), 1) for v in st.normal)) for st in prj.stickers)
        return (id(prj), len(prj._undo), len(prj._redo), self.placed_list.currentRow(), rows,
                tuple(sorted(self.hidden_ids)), tuple(sorted(getattr(self, "hidden_models", ()))))

    def _stk_icon(self, st):
        from ..gui import thumb_icon

        got = self._stk_icons.get(id(st.image))
        if got is not None and got[0] is st.image:
            return got[1]
        if len(self._stk_icons) > 2 * len(self.project.stickers) + 16:
            self._stk_icons.clear()
        icon = thumb_icon(st.image, ICON_PX)
        self._stk_icons[id(st.image)] = (st.image, icon)
        return icon

    def _refill_stickers(self):
        self._stk_rows_key = None
        self._fill_stickers()

    def _fill_stickers(self):
        """Fill the list again when its rows changed; else just follow the selected sticker."""
        prj = self.project
        query = self.stk_find.text().strip().lower()
        hidden_m = set(getattr(self, "hidden_models", ()))
        rows = []
        for i, st in enumerate(prj.stickers):
            where = sticker_where(prj, st)
            name = st.name or "Sticker"
            if query and query not in name.lower() and query not in where.lower():
                continue
            hidden = st.building_id in self.hidden_ids or st.model_id in hidden_m
            rows.append((i, st, name, where, hidden))
        key = (id(prj), tuple((i, id(st), name, where, hidden, round(float(st.width), 2), round(float(st.height), 2))
                              for i, st, name, where, hidden in rows))
        lst = self.stk_list
        if key != self._stk_rows_key:
            self._stk_rows_key = key
            lst.blockSignals(True)
            lst.clear()
            for i, st, name, where, hidden in rows:
                text = f"{name}\n{where}\n{st.width:.2f} × {st.height:.2f} m" + (" · hidden" if hidden else "")
                it = QtWidgets.QListWidgetItem(self._stk_icon(st), text)
                it.setData(Qt.UserRole, i)
                it.setToolTip(f"{name} — {where}\nClick: select it and turn the view to it · double-click or F2: "
                              "rename · Delete: delete it")
                lst.addItem(it)
            lst.blockSignals(False)
        self._stk_follow_selection()
        n = len(prj.stickers)
        self.stk_count.setText(f"{n} sticker{'s' if n != 1 else ''} in the scene"
                               + (f" · {len(rows)} found" if query else ""))
        self.stk_empty.setVisible(n == 0)

    def _stk_follow_selection(self):
        """The row of the selected sticker is highlighted, and its name is in the Name box."""
        row = self.placed_list.currentRow()
        lst = self.stk_list
        lst.blockSignals(True)
        found = None
        for k in range(lst.count()):
            if lst.item(k).data(Qt.UserRole) == row:
                found = lst.item(k)
                break
        if found is not None:
            lst.setCurrentItem(found)
            lst.scrollToItem(found)
        else:
            lst.setCurrentRow(-1)
            lst.clearSelection()
        lst.blockSignals(False)
        st = self.current_sticker()
        if not self.stk_name.hasFocus():
            self.stk_name.setText(st.name if st is not None else "")
        for w in (self.stk_name, self.stk_zoom_btn, self.stk_delete_btn):
            w.setEnabled(st is not None)

    def _stk_sticker(self, item):
        if item is None:
            return None
        i = item.data(Qt.UserRole)
        stickers = self.project.stickers
        return stickers[i] if isinstance(i, int) and 0 <= i < len(stickers) else None

    def _stk_chosen(self, item):
        """A row clicked (or reached with the arrow keys): that sticker is selected in the view and shown."""
        st = self._stk_sticker(item)
        if st is None:
            return
        if self.click_mode != "select":
            self.set_mode("select")  # so its grips show and a drag in the view moves it
        self._select_sticker(st, only=True)
        self.zoom_to_sticker(st)
        self.statusBar().showMessage(f"Selected '{st.name}' · {sticker_where(self.project, st)} · drag it in the view "
                                     "to move it, pull its grips to resize it")

    def _stk_rename_from_box(self):
        st = self.current_sticker()
        text = self.stk_name.text().strip()
        if st is not None and text and text != st.name:
            self.rename_sticker(st, text)

    def rename_sticker(self, st, name) -> bool:
        """Give a placed sticker a new name (one undo step)."""
        name = str(name).strip()
        i = self._sticker_index(st)
        if i < 0 or not name or name == st.name:
            return False
        self.project.update_sticker(st, name=name)
        self._refresh_placed_list(select=i)
        self._refresh_sections()
        self._tray_sig.pop("stickers", None)
        self.refresh()
        self.statusBar().showMessage(f"Sticker renamed '{name}' (Ctrl+Z to undo)")
        return True

    def _stk_ask_rename(self, st):
        if st is None:
            return
        text, ok = QtWidgets.QInputDialog.getText(self, "Rename sticker", "Name", text=st.name)
        if ok:
            self.rename_sticker(st, text)

    def _stk_delete_current(self):
        st = self.current_sticker()
        if st is not None:
            self.delete_sticker()
            self.statusBar().showMessage(f"Deleted sticker '{st.name}' (Ctrl+Z to undo)")

    def _stk_menu(self, pos):
        item = self.stk_list.itemAt(pos)
        st = self._stk_sticker(item)
        if st is None:
            return
        self._stk_chosen(item)
        menu = QtWidgets.QMenu(self)
        menu.addAction("Zoom to", lambda: self.zoom_to_sticker(st))
        menu.addAction("Rename…", lambda: self._stk_ask_rename(st))
        if st.building_id is not None and self.project.building(st.building_id) is not None:
            menu.addAction("Select its building", lambda: (self._unselect_sticker(),
                                                           self._select_building(st.building_id)))
        menu.addSeparator()
        menu.addAction("Delete", self._stk_delete_current)
        menu.exec(self.stk_list.viewport().mapToGlobal(pos))


class _StickerListKeys(QtCore.QObject):
    """Delete and F2 (rename) in the Stickers in scene list."""

    def __init__(self, win):
        super().__init__(win)
        self.win = win

    def eventFilter(self, obj, e):
        if e.type() == QtCore.QEvent.KeyPress:
            if e.key() in (Qt.Key_Delete, Qt.Key_Backspace):
                self.win._stk_delete_current()
                return True
            if e.key() == Qt.Key_F2:
                self.win._stk_ask_rename(self.win.current_sticker())
                return True
        return False
