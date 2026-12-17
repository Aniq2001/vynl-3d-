"""The section box (a part of the main window): a box round the selection or the whole model cuts away what is outside.

Each of its six faces has a grip: press and drag it, or click it, move and click again; a typed number moves the face by
exactly that far. Esc puts the face back, Enter ends and leaves the cut on. The box is kept with the design."""
from __future__ import annotations

import numpy as np
import pyvista as pv
import vtk
from PySide6 import QtGui

from .. import batch5 as b5
from .. import panel_data
from ..modeling import line_ray_param

MODE = "sectionbox"
LABEL = "Section Box"
HINT = ("Section Box: drag an orange grip, or click it, move and click again · type a distance · "
        "Enter: done, the cut stays · Esc: back")
STEPS = ("Cut the view with a box, to look inside.",
         ["Select what to look into (nothing selected: the whole model).",
          "Drag a grip of the box into the model, or click it, move and click again."],
         ["Type a distance: the face moves exactly that far", "Enter: done, the cut stays",
          "Esc: the face goes back", "View › Section Box: switch the cut on and off, or take the box away"])
ORANGE = "#F37021"
PICK_PX = 16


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
                self._tool_chosen(MODE)
            self._sb_sync()
            return bool(on)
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
            p = vtk.vtkPlane()
            p.SetOrigin(*sp["origin"])
            p.SetNormal(*sp["normal"])
            cutters.append(p)
        get = self.plotter.actors.get
        for a in [*self.model_actors, *self.sticker_actors.values(), self.points_actor, self.outline_actor,
                  self.highlight_actor, get("style_edges"), get("back_edges"), get("tag_dashes")]:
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
        key = None if box is None or not (box["on"] or tool) else (
            tuple(np.round([*box["lo"], *box["hi"]], 5)), tool, self._sb_over, self._sb_move is not None)
        if key == self._sb_key and (key is None or "sbox_frame" in self.plotter.actors):
            return
        self._sb_key = key
        self._sb_sync()
        for name in ("sbox_frame", "sbox_grips", "sbox_hot"):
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
        rest = [b5.face_centre(box, f) for f in range(6) if f != hot]
        self.plotter.add_mesh(pv.PolyData(np.array(rest)), color=ORANGE, point_size=14, name="sbox_grips", **dots, **look)
        if hot is not None:
            self.plotter.add_mesh(pv.PolyData(b5.face_centre(box, hot)[None]), color="#FFD166", point_size=20,
                                  name="sbox_hot", **dots, **look)

    # ------------------------------------------------------------------ the tool
    def _su_tools_mode_changed(self, mode):
        super()._su_tools_mode_changed(mode)
        if self._sb_move is not None:
            self._sb_back()
        self._sb_over = self._sb_last = None
        if mode == MODE:
            if self.section_box() is None:
                bounds = self._sb_bounds(chosen=True)
                if bounds is None:
                    self._hint("Section Box: draw or open a model first")
                    return
                self._sb_keep(b5.box_round(*bounds))
            elif not self.section_box()["on"]:
                self._sb_keep({**self.section_box(), "on": True})
        if mode == MODE or self._sb_key is not None:
            self._sb_draw()
            self.plotter.render()

    def _tool_busy(self) -> bool:
        return bool(super()._tool_busy() or self._sb_move is not None)

    def _cancel_drawing(self):
        super()._cancel_drawing()
        if self._sb_move is not None:
            self._sb_back()

    def _sb_grip_at(self, x, y):
        box = self.section_box()
        if box is None:
            return None
        near = PICK_PX * self.plotter.interactor.devicePixelRatioF()
        best = None
        for f in range(6):
            px, py = self._label_display(b5.face_centre(box, f))
            d = max(abs(px - x), abs(py - y))
            if d <= near and (best is None or d < best[0]):
                best = (d, f)
        return None if best is None else best[1]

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
        out, step = t - mv["t0"], self._snap_step()
        mv["out"] = round(out / step) * step if step else out
        self._sb_live = b5.move_face(mv["box"], mv["face"], mv["out"])
        self._sb_redraw()
        self.statusBar().showMessage(f"Section Box: {abs(mv['out']):.2f} m {'out' if mv['out'] > 0 else 'in'} · "
                                     "click, or type a distance")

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
                self._hint("Click one of the box's orange grips")
        return True

    def _su_draw_move(self, x, y) -> bool:
        if self.click_mode != MODE:
            return super()._su_draw_move(x, y)
        if self._sb_move is not None:
            self._sb_to(x, y)
        else:
            over = self._sb_grip_at(x, y)
            if over != self._sb_over:
                self._sb_over = over
                self._sb_draw()
                self.plotter.render()
        return True

    def _su_draw_typed(self, text) -> bool:
        if self.click_mode != MODE:
            return super()._su_draw_typed(text)
        try:
            v = float(str(text).strip().lower().removesuffix("m").strip().replace(",", "."))
        except ValueError:
            return False
        if not np.isfinite(v):
            return False
        if self._sb_move is not None:
            self._sb_drop(v * (1.0 if self._sb_move["out"] > 0 else -1.0))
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
        self.statusBar().showMessage("The section box stays · View › Section plane switches it off or takes it away")
        return True
