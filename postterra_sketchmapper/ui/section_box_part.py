"""The section box (a part of the main window): a box round the selection or the whole model cuts away what is outside.

Each of its six faces has a grip with a double arrow: press and drag it (or the face itself), or click it, move and click
again; a typed number moves the face by exactly that far. Esc puts the face back, Enter or Tab ends and leaves the cut
on. The box is kept with the design.

As IngeTrazo's (our own code; IngeTrazo is GPL, only what its tool does on screen was looked at): with things selected
the tool makes a NEW box round them (5 % more on every side, at least 1 cm); with nothing selected it takes up the box
there is. The face under the mouse lights up; a face moves freely, and is pulled level with a corner or a middle of an
edge under the mouse when it comes within 8 px of it; its distance shows at the face."""
from __future__ import annotations

import numpy as np
import pyvista as pv
from PySide6 import QtCore, QtGui

from .. import batch5 as b5
from .. import panel_data
from .._vtk import vtkPlane  # not the whole of vtk: the window starts without it (tests/test_speed.py)
from ..modeling import line_ray_param

MODE = "sectionbox"
LABEL = "Section Box"
HINT = "Drag a face of the box to move it; type a distance while dragging to set it. Enter or Tab: done"
STEPS = ("Cut the view with a box, to look inside.",
         ["Select what to look into (nothing selected: the whole model).",
          "Drag a grip of the box into the model, or click it, move and click again."],
         ["Type a distance: the face moves exactly that far", "Enter: done, the cut stays",
          "Esc: the face goes back", "View › Section Box: switch the cut on and off, or take the box away"])
ORANGE = "#F37021"
PICK_PX = 9  # a grip this near (screen pixels) wins over the face behind it
ARROW_PX = 22  # each half of a grip's double arrow, on the screen
MAGNET_PX = 8  # a face this near the level of a corner under the mouse goes level with it
MARGIN = 0.05  # a new box is this share of its largest side bigger on every side ...
MARGIN_MIN = 0.01  # ... and at least this (m)
NO_BOX = "No section box: place one with the Section Box tool"
EMPTY = "Nothing to put a section box around yet"


def box_around(lo, hi) -> dict:
    """A new box round lo..hi: 5 % of its largest side more on every side, at least 1 cm."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    m = max(MARGIN_MIN, MARGIN * float((hi - lo).max()))
    return {"lo": [float(v) for v in lo - m], "hi": [float(v) for v in hi + m], "on": True}


def face_hit(box, o, ray):
    """The face (0..5) a ray from *o* meets first: from outside, the one it goes in by; from inside, the one ahead."""
    lo, hi = np.asarray(box["lo"], float), np.asarray(box["hi"], float)
    o, ray = np.asarray(o, float), np.asarray(ray, float)
    t_in, t_out, f_in, f_out = -np.inf, np.inf, None, None
    for i in range(3):
        if abs(ray[i]) < 1e-12:
            if o[i] < lo[i] or o[i] > hi[i]:
                return None
            continue
        t1, t2 = (lo[i] - o[i]) / ray[i], (hi[i] - o[i]) / ray[i]
        a, b = (2 * i, 2 * i + 1) if t1 < t2 else (2 * i + 1, 2 * i)
        if min(t1, t2) > t_in:
            t_in, f_in = min(t1, t2), a
        if max(t1, t2) < t_out:
            t_out, f_out = max(t1, t2), b
    if t_in > t_out or t_out < 0:
        return None
    return f_in if t_in > 0 else f_out


def face_corners(box, face: int) -> np.ndarray:
    """The four corners of face 0..5, round it."""
    lo, hi = np.asarray(box["lo"], float), np.asarray(box["hi"], float)
    i = face // 2
    j, k = [a for a in range(3) if a != i]
    out = []
    for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)):
        p = lo.copy()
        p[i] = hi[i] if face % 2 else lo[i]
        p[j] = hi[j] if u else lo[j]
        p[k] = hi[k] if v else lo[k]
        out.append(p)
    return np.array(out)


class _SbTab(QtCore.QObject):
    """Tab ends the Section Box, before Qt moves the focus on."""

    def __init__(self, win):
        super().__init__(win)
        self.win = win

    def eventFilter(self, obj, e):
        if (e.type() == QtCore.QEvent.KeyPress and e.key() == QtCore.Qt.Key_Tab
                and getattr(self.win, "click_mode", None) == MODE):
            self.win._ext_finish()
            return True
        return False


def add_tool(win, mode, label, hint, steps, icon):
    """One more tool of the window: its hint, its Instructor page, its name and its action."""
    from .. import gui as _gui
    from . import tray as _tray

    _gui.STEP_HINTS[mode] = hint
    _tray.INSTRUCTOR.setdefault(mode, steps)
    win.tool_labels = dict(getattr(win, "tool_labels", {}), **{mode: label})
    act = QtGui.QAction(label, win, checkable=True, toolTip=f"{label} · {hint.split(': ', 1)[-1]}")
    act.setProperty("tablerIcon", icon)
    act.triggered.connect(lambda *_: win._tool_chosen(mode))
    group = win.tool_actions["select"].actionGroup()
    if group is not None:
        group.addAction(act)
    win.tool_actions[mode] = act
    return act


class SectionBoxPart:
    _sb_move = None  # the face being moved: {"face", "box" (as it was), "t0", "out", "press"}
    _sb_live = None  # the box as it looks while a face moves
    _sb_last = None  # (face, the box before, which way) of the last move: typing a number makes it exact
    _sb_over = None
    _sb_key = None
    _sb_hold = False

    def _install_section_box(self) -> tuple:
        act = self._sb_tool = add_tool(self, MODE, LABEL, HINT, STEPS, "section-box")
        tools = self._menu_named("Tools")
        acts = tools.actions()
        at = acts.index(self.tool_actions["section"]) if self.tool_actions["section"] in acts else len(acts) - 1
        tools.insertAction(acts[at + 1] if at + 1 < len(acts) else None, act)
        self._sb_cut_act = QtGui.QAction("Cut with the section box", self, checkable=True,
                                         toolTip="Show the model cut by its section box, or whole")
        self._sb_cut_act.triggered.connect(self._sb_switch)
        self._sb_off_act = QtGui.QAction("Remove the section box", self,
                                         toolTip="Take the section box away; the model shows whole again")
        self._sb_off_act.triggered.connect(lambda *_: self.remove_section_box())
        view = self._menu_named("View")
        sub = next((a.menu() for a in view.actions() if a.menu() and a.text().replace("&", "") == "Section plane"), view)
        sub.addSeparator()
        sub.addActions([self._sb_cut_act, self._sb_off_act])
        self._sb_sync()
        self._sb_tab = _SbTab(self)
        for w in (self, self.plotter.interactor):
            w.installEventFilter(self._sb_tab)

        def run(text=""):
            word = text.strip().lower()
            if word in ("off", "on"):
                return self._sb_switch(word == "on")
            if word in ("remove", "delete", "none"):
                return self.remove_section_box()
            self._tool_chosen(MODE)
            return self.click_mode == MODE

        return [("sectionbox", "sbox boxcut", "Cut the view with a box (SECTIONBOX ON, OFF or REMOVE).", LABEL)], {
            "sectionbox": run}

    # ------------------------------------------------------------------ the box
    def section_box(self) -> dict | None:
        prj = getattr(self, "project", None)
        return self._sb_live or (panel_data.get(prj, "section_box") if prj is not None else None)

    def _sb_bounds(self, chosen=False):
        """(lo, hi) of the selection (or of every building and model), None when there is nothing."""
        prj = self.project
        bids, mids = self._selection() if chosen else ((), ())
        if not bids and not mids:
            bids, mids = {b.id for b in prj.buildings}, {m.id for m in prj.models}
        if not bids and not mids:
            return None
        lo, hi = self._selection_bounds(bids, mids)
        return np.asarray(lo, float), np.asarray(hi, float)

    def _sb_keep(self, box) -> bool:
        done = panel_data.put(self.project, section_box=box)
        self._sb_live = None
        self._sb_redraw()
        return done

    def remove_section_box(self) -> bool:
        if self.section_box() is None:
            self._hint("There is no section box")
            return False
        self._sb_move = self._sb_last = None
        self._sb_keep(None)
        if self.click_mode == MODE:
            self.set_mode("select")
        self.statusBar().showMessage("The section box is gone (Ctrl+Z to undo)")
        return True

    def _sb_switch(self, on) -> bool:
        box = panel_data.get(self.project, "section_box")
        if box is None:
            if on:
                self.statusBar().showMessage(NO_BOX, 4000)
            self._sb_sync()
            return False
        self._sb_keep({**box, "on": bool(on)})
        self.statusBar().showMessage("The section box cuts the model" if on else
                                     "The model shows whole; its section box is kept")
        return True

    def _sb_sync(self):
        if getattr(self, "_sb_cut_act", None) is not None:
            box = self.section_box()
            self._sb_cut_act.setChecked(bool(box and box["on"]))
            self._sb_off_act.setEnabled(box is not None)

    # ------------------------------------------------------------------ the cut
    def _apply_section(self):
        box = self.section_box()
        if box is None or not box["on"]:
            super()._apply_section()
            self._sb_draw()
            return
        self._sb_hold = True  # the cut faces are filled once, for all planes together
        try:
            super()._apply_section()
        finally:
            self._sb_hold = False
        own = list(self.project.active_section_planes()) if self.section_on else []
        bounds = self._sb_bounds()
        planes = b5.box_planes(box, *(bounds or (None, None)), room=b5.VTK_PLANES - len(own))
        cutters = []
        for sp in [*own, *planes]:
            p = vtkPlane()
            p.SetOrigin(*sp["origin"])
            p.SetNormal(*sp["normal"])
            cutters.append(p)
        get = self.plotter.actors.get
        for a in [*self.model_actors, *self.sticker_actors.values(), self.points_actor, self.outline_actor,
                  self.highlight_actor, get("style_edges"), get("back_edges"), get("tag_dashes"),
                  *self._roof_dot_actors()]:
            mapper = a.GetMapper() if a is not None else None
            if mapper is not None:
                mapper.RemoveAllClippingPlanes()
                for p in cutters:
                    mapper.AddClippingPlane(p)
        self._render_section_fills([] if self._sb_move is not None else [*own, *planes], cutters)  # filled at the end
        self._sb_draw()

    def _render_section_fills(self, active_planes, vtk_planes):
        if not self._sb_hold:
            super()._render_section_fills(active_planes, vtk_planes)

    def _sb_redraw(self):
        self._apply_section()
        self._sb_sync()
        self.plotter.render()

    def _sb_draw(self):
        """The box's frame, and its grips while the tool is on; nothing is made again while they stay the same."""
        box = self.section_box()
        tool = self.click_mode == MODE
        cam = self.plotter.renderer.GetActiveCamera()
        key = None if box is None or not (box["on"] or tool) else (
            tuple(np.round([*box["lo"], *box["hi"]], 5)), tool, self._sb_over, self._sb_move is not None,
            tuple(np.round([*cam.GetPosition(), *cam.GetFocalPoint(), cam.GetParallelScale()], 4)) if tool else None)
        if key == self._sb_key and (key is None or "sbox_frame" in self.plotter.actors):
            return
        self._sb_key = key
        self._sb_sync()
        for name in ("sbox_frame", "sbox_grips", "sbox_hot", "sbox_arrows", "sbox_face", "sbox_face_line",
                     "sbox_label", "sbox_label-labels"):
            if name in self.plotter.actors:
                self.plotter.remove_actor(name, render=False)
        if key is None:
            return
        lines = b5.box_edges(box)
        cells, n = [], 0
        for ln in lines:
            cells += [len(ln), *range(n, n + len(ln))]
            n += len(ln)
        look = {"pickable": False, "render": False, "reset_camera": False, "lighting": False}
        self.plotter.add_mesh(pv.PolyData(np.vstack(lines), lines=np.array(cells)), color=ORANGE,
                              line_width=2.0 if tool else 1.2, name="sbox_frame", **look)
        if not tool:
            return
        hot = self._sb_move["face"] if self._sb_move is not None else self._sb_over
        dots = {"style": "points", "render_points_as_spheres": True}
        self.plotter.add_mesh(pv.PolyData(np.array([b5.face_centre(box, f) for f in range(6)])), color=ORANGE,
                              point_size=11, name="sbox_grips", **dots, **look)
        arrows = [a for f in range(6) for a in self._sb_arrow(box, f)]
        if arrows:
            from ..gui import lines_mesh

            self.plotter.add_mesh(lines_mesh(arrows), color=ORANGE, line_width=1.5, name="sbox_arrows", **look)
        if hot is not None:  # the face under the mouse (or moving): heavier, and lit
            ring = face_corners(box, hot)
            self.plotter.add_mesh(pv.PolyData(ring, faces=np.array([4, 0, 1, 2, 3])), color=ORANGE, opacity=0.15,
                                  name="sbox_face", **look)
            self.plotter.add_mesh(pv.PolyData(np.vstack([ring, ring[:1]]), lines=np.array([5, 0, 1, 2, 3, 4])),
                                  color=ORANGE, line_width=2.5, name="sbox_face_line", **look)
            self.plotter.add_mesh(pv.PolyData(b5.face_centre(box, hot)[None]), color=ORANGE, point_size=15,
                                  name="sbox_hot", **dots, **look)
        mv = self._sb_move
        if mv is not None and abs(mv["out"]) > 1e-9:  # how far it has moved, at the face
            vs = self.view_style
            self.plotter.add_point_labels(b5.face_centre(box, mv["face"])[None], [f"{abs(mv['out']):.2f} m"],
                                          name="sbox_label", font_size=13, text_color=vs.label_text,
                                          shape_color=vs.label_bg, shape_opacity=0.92, show_points=False,
                                          always_visible=True, reset_camera=False, render=False)

    def _sb_per_px(self, p) -> float:
        """Metres for one screen pixel at world point *p*."""
        cam = self.plotter.renderer.GetActiveCamera()
        side = np.cross(np.asarray(cam.GetDirectionOfProjection(), float), np.asarray(cam.GetViewUp(), float))
        side = side / max(float(np.linalg.norm(side)), 1e-12)
        a, b = (np.asarray(self._label_display(q), float)[:2] for q in (p, p + side))
        return 1.0 / max(float(np.linalg.norm(b - a)), 1e-9)

    def _sb_arrow(self, box, face) -> list:
        """A grip's double arrow along the face's normal, ARROW_PX each way on the screen."""
        try:
            c, d = b5.face_centre(box, face), b5.face_out(face)
            m = self._sb_per_px(c)
        except (AttributeError, TypeError, ValueError):
            return []
        a, b = c - d * ARROW_PX * m, c + d * ARROW_PX * m
        cam = self.plotter.renderer.GetActiveCamera()
        side = np.cross(d, np.asarray(cam.GetDirectionOfProjection(), float))
        if np.linalg.norm(side) < 1e-6:
            return [np.array([a, b])]
        side = side / np.linalg.norm(side) * 4 * m
        head = 6 * m
        return [np.array([a, b]), np.array([b - d * head + side, b, b - d * head - side]),
                np.array([a + d * head + side, a, a + d * head - side])]

    # ------------------------------------------------------------------ the tool
    def _su_tools_mode_changed(self, mode):
        super()._su_tools_mode_changed(mode)
        if self._sb_move is not None:
            self._sb_back()
        self._sb_over = self._sb_last = None
        if mode == MODE:
            bids, mids = self._selection()
            if bids or mids or self.section_box() is None:  # a new box round the selection (or the whole model)
                bounds = self._sb_bounds(chosen=True)
                if bounds is None:
                    self.statusBar().showMessage(EMPTY, 4000)
                    self._hint(EMPTY)
                    return
                self._sb_keep(box_around(*bounds))
                if bids or mids:
                    self._set_selection(set(), set())
            elif not self.section_box()["on"]:
                self._sb_keep({**self.section_box(), "on": True})
            self._hint(HINT)
        if mode == MODE or self._sb_key is not None:
            self._sb_draw()
            self.plotter.render()

    def _tool_busy(self) -> bool:
        return bool(super()._tool_busy() or self._sb_move is not None)

    def _sb_grip_at(self, x, y):
        box = self.section_box()
        if box is None:
            return None
        near = PICK_PX * self.plotter.interactor.devicePixelRatioF()
        best = None
        for f in range(6):
            px, py = self._label_display(b5.face_centre(box, f))
            d = float(np.hypot(px - x, py - y))
            if d <= near and (best is None or d < best[0]):
                best = (d, f)
        if best is not None:
            return best[1]
        o, ray = self._display_ray(x, y)  # else the face itself
        return face_hit(box, o, ray)

    def _sb_take(self, face, x, y, press=None):
        box = panel_data.get(self.project, "section_box")
        o, ray = self._display_ray(x, y)
        t0 = line_ray_param(b5.face_centre(box, face), b5.face_out(face), o, ray)
        self._sb_move = {"face": face, "box": box, "t0": t0, "out": 0.0, "press": press}
        self._sb_live = box
        self._hint("Move the face · click, or type a distance · Esc: back")

    def _sb_to(self, x, y):
        mv = self._sb_move
        o, ray = self._display_ray(x, y)
        t = line_ray_param(b5.face_centre(mv["box"], mv["face"]), b5.face_out(mv["face"]), o, ray)
        if not (np.isfinite(t) and np.isfinite(mv["t0"])):
            return
        mv["out"] = self._sb_magnet(mv, t - mv["t0"], x, y)
        self._sb_live = b5.move_face(mv["box"], mv["face"], mv["out"])
        self._sb_redraw()
        self.statusBar().showMessage(f"Distance {abs(mv['out']):.2f} m {'out' if mv['out'] > 0 else 'in'} · "
                                     "click, or type a distance")

    def _sb_magnet(self, mv, out, x, y) -> float:
        """*out*, or level with a corner / edge middle under the mouse when the face is within MAGNET_PX of it."""
        try:
            raw = self._tape_point(x, y)
            p = None if raw is None else self._ext_snap(raw, x, y)
        except (AttributeError, IndexError, TypeError, ValueError):
            return out
        if p is None or float(np.linalg.norm(np.asarray(p, float) - np.asarray(raw, float))) < 1e-9:
            return out  # nothing definite there (a point along an edge does not pull)
        face, box = mv["face"], mv["box"]
        i, d = face // 2, b5.face_out(face)
        level = float((np.asarray(p, float)[i] - b5.face_centre(box, face)[i]) * d[i])
        c = b5.face_centre(box, face)
        a, b = (np.asarray(self._label_display(c + d * v), float)[:2] for v in (out, level))
        near = MAGNET_PX * self.plotter.interactor.devicePixelRatioF()
        return level if float(np.linalg.norm(a - b)) <= near else out

    def _sb_drop(self, out=None) -> bool:
        mv, self._sb_move = self._sb_move, None
        out = mv["out"] if out is None else out
        self._sb_last = (mv["face"], mv["box"], 1.0 if out > 0 else -1.0)
        done = self._sb_keep(b5.move_face(mv["box"], mv["face"], out))
        self._hint(HINT)
        return done

    def _sb_back(self):
        self._sb_move = self._sb_live = None
        self._sb_redraw()

    def _size_box_press(self, x, y) -> bool:
        """The window asks this on each press: a press on a grip takes it, and the view doesn't turn."""
        if self.click_mode == MODE:
            if self._sb_move is not None:
                return True  # the second click: it ends on the release
            face = self._sb_grip_at(x, y)
            if face is not None:
                self._sb_take(face, x, y, press=(x, y))
                return True
            return False
        return super()._size_box_press(x, y)

    def _photo_place_release(self, x, y) -> bool:
        """The first thing the window asks on each release: the end of a drag puts the face down."""
        mv = self._sb_move
        if self.click_mode != MODE or mv is None:
            return super()._photo_place_release(x, y)
        press, mv["press"] = mv["press"], None
        self._press_pos = None
        if press is None or abs(x - press[0]) + abs(y - press[1]) > 4:
            self._sb_to(x, y)
            self._sb_drop()
        return True  # a click on the grip: the face follows the mouse until the next one

    def _cad_click(self, x, y, ctrl=False) -> bool:
        if super()._cad_click(x, y, ctrl):
            return True
        if self.click_mode != MODE:
            return False
        if self._sb_move is not None:
            self._sb_to(x, y)
            self._sb_drop()
        else:
            face = self._sb_grip_at(x, y)
            if face is not None:
                self._sb_take(face, x, y)
            else:
                self._hint("Click a face of the box, or one of its orange grips")
        return True

    def _su_draw_move(self, x, y) -> bool:
        if self.click_mode != MODE:
            return super()._su_draw_move(x, y)
        if self._sb_move is not None:
            self._sb_to(x, y)
        else:
            self._sb_over = self._sb_grip_at(x, y)
            key = self._sb_key
            self._sb_draw()  # (made again only when the face under the mouse or the view changed: arrows keep size)
            if self._sb_key != key:
                self.plotter.render()
        return True

    def _su_draw_typed(self, text) -> bool:
        if self.click_mode != MODE:
            return super()._su_draw_typed(text)
        from .. import cad

        t = str(text).strip().replace(",", ".")
        sign = -1.0 if t.startswith("-") else 1.0
        try:
            v = sign * float(cad.parse_length(t.lstrip("+-").strip()))
        except (cad.CadInputError, ValueError, TypeError):
            return False
        if not np.isfinite(v):
            return False
        if self._sb_move is not None:
            self._sb_drop(v * (-1.0 if self._sb_move["out"] < 0 else 1.0))  # before any movement: out
        elif self._sb_last is not None:
            face, box, way = self._sb_last
            self._sb_keep(b5.move_face(box, face, v * way))
        else:
            self._hint("Click a grip of the box first, then type how far")
            return True
        self.statusBar().showMessage(f"Section Box: moved {abs(v):g} m (Ctrl+Z to undo)")
        return True

    def _ext_finish(self) -> bool:
        if super()._ext_finish():
            return True
        if self.click_mode != MODE:
            return False
        if self._sb_move is not None:
            self._sb_drop()
        self.set_mode("select")
        self._set_selection(set(), set())
        self.statusBar().showMessage("The section box stays · View › Section plane switches it off or takes it away")
        return True
