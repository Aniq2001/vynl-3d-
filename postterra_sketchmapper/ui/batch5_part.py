"""Cut in two with a plane, take apart into loose pieces, change 3D Text later, aim north, templates, a second window,
the selection as a design of its own, show one tag only (a part of the main window). The sums are in batch5.py."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pyvista as pv
from PySide6 import QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import batch5 as b5
from .. import panel_data, solid_ops
from . import store
from .section_box_part import ORANGE, add_tool
from .sketchup_tools import Text3DDialog, text_axes

SPLIT, NORTH = "splitplane", "north"
SPLIT_LABEL, NORTH_LABEL = "Split with Plane", "North"
SPLIT_HINT = ("Split with Plane: point at a wall and click to cut straight through there · Shift: a level cut · "
              "type how far from the end")
NORTH_HINT = "North: click a point, then click where north is · or type degrees, clockwise from the green axis"


def _number(text):
    try:
        v = float(str(text).strip().lower().removesuffix("m").removesuffix("°").strip().replace(",", "."))
    except ValueError:
        return None
    return v if np.isfinite(v) else None


class TemplateDialog(QtWidgets.QDialog):
    """The saved templates: pick one to start a new design from."""

    def __init__(self, parent, folder):
        super().__init__(parent)
        self.setWindowTitle("New from template")
        self.folder = folder
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(QtWidgets.QLabel("Start a new design from:"))
        self.list = QtWidgets.QListWidget()
        self.list.setMinimumSize(320, 180)
        self.list.itemDoubleClicked.connect(lambda *_: self.accept())
        lay.addWidget(self.list)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Open | QtWidgets.QDialogButtonBox.Cancel)
        self.remove_btn = buttons.addButton("Remove…", QtWidgets.QDialogButtonBox.ActionRole)
        self.remove_btn.clicked.connect(self._remove)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self.open_btn = buttons.button(QtWidgets.QDialogButtonBox.Open)
        lay.addWidget(buttons)
        self.fill()

    def fill(self):
        self.list.clear()
        for p in b5.templates(self.folder):
            it = QtWidgets.QListWidgetItem(p.stem)
            it.setData(Qt.UserRole, str(p))
            self.list.addItem(it)
        self.list.setCurrentRow(0)
        for b in (self.open_btn, self.remove_btn):
            b.setEnabled(self.list.count() > 0)

    def path(self) -> str | None:
        it = self.list.currentItem()
        return None if it is None else it.data(Qt.UserRole)

    def _remove(self):
        path = self.path()
        if path and QtWidgets.QMessageBox.question(
                self, "Remove the template", f"Delete the template “{Path(path).stem}”? This can't be undone.",
        ) == QtWidgets.QMessageBox.Yes:
            Path(path).unlink(missing_ok=True)
            self.fill()


class Batch5Part:
    _sp_cut = None  # what Split with Plane would do now: {"bids", "mids", "origin", "normal", "lo", "hi"}
    _ob_camera = None  # the camera of a slanted view (Oblique Projection)
    _no_from = None  # North: the first point
    _tags_before = None  # {tag: shown} before "Show only this tag"

    def _install_batch5(self) -> tuple:
        menu = {t: self._menu_named(t) for t in ("File", "Edit", "Tools")}
        specs, runs = [], {}

        def after(m, *starts):
            acts = m.actions()
            at = next((i for s in starts for i, a in enumerate(acts) if a.text().replace("&", "").startswith(s)), None)
            return None if at is None or at + 1 >= len(acts) else acts[at + 1]

        def entry(m, starts, text, tip, name, aliases, fn):
            act = QtGui.QAction(text, self, toolTip=tip)
            act.triggered.connect(lambda *_: fn())
            m.insertAction(after(m, *starts), act)
            specs.append((name, aliases, tip + ".", text.rstrip("…")))
            runs[name] = fn
            return act

        split = add_tool(self, SPLIT, SPLIT_LABEL, SPLIT_HINT,
                         ("Cut a building or a model in two.",
                          ["Point at a wall: the cut shows, straight through.", "Click to cut there."],
                          ["Shift: a level cut", "Type a number, then Enter: that far from the end",
                           "Split at the Section Plane: cuts at any slope"]), "split-plane")
        north = add_tool(self, NORTH, NORTH_LABEL, NORTH_HINT,
                         ("Say where north is, for the sun and the maps.",
                          ["Click a point.", "Aim at north and click (each 15° catches)."],
                          ["Type degrees: clockwise from the green axis", "The model itself doesn't move"]), "north")
        menu["Tools"].insertAction(after(menu["Tools"], "Solid Tools", "Outer Shell"), split)
        menu["Tools"].insertAction(after(menu["Tools"], "Protractor", "Measure"), north)
        entry(menu["Tools"], (SPLIT_LABEL,), "Split at the Section Plane",
              "Cut the selection in two along the active section plane", "splitsection", "cutsection",
              lambda _t="": self.split_at_section())
        entry(menu["Edit"], ("Explode",), "Split into Pieces",
              "Every loose part of the selection becomes a thing of its own", "pieces", "splitpieces",
              lambda _t="": self.split_into_pieces())
        entry(menu["Edit"], ("Split into Pieces",), "Edit 3D Text…",
              "Change the words, letters or size of the selected 3D Text", "edittext", "textedit edit3dtext",
              lambda text="": self.edit_3d_text({"text": text} if text else None))
        file = menu["File"]
        entry(file, ("New model",), "New from template…", "Start a new design from a saved template", "newtemplate",
              "template", lambda name="": self.new_from_template(name or None))
        entry(file, ("New from template",), "New window", "Open a second window of the app, with its own design",
              "newwindow", "window2", lambda _t="": self.new_window())
        entry(file, ("Save as",), "Save as template…", "Keep this design to start others from", "savetemplate",
              "templatesave", lambda name="": self.save_template(name or None))
        entry(file, ("Save as template",), "Save the selection as a design…",
              "The selected buildings and models alone, as a project file", "saveselection", "savesel",
              lambda path="": self.save_selection(path or None))
        camera = next((a.menu() for a in self._menu_named("View").actions()
                       if a.menu() and a.text().replace("&", "") == "Camera"), self._menu_named("View"))
        slanted = camera.addMenu("Oblique Projection")
        for name in b5.OBLIQUE:
            act = slanted.addAction(name, lambda n=name: self.set_oblique(n))
            act.setToolTip("A slanted drawing view: sizes read true; it ends when the view is turned")
        edit = menu["Edit"]
        for text, tip, fn in (("Reverse Faces", "Turn the faces of the selected buildings over",
                               lambda *_: self.reverse_faces_selection()),
                              ("Orient Faces", "All faces of the selected buildings point outwards",
                               lambda *_: self.orient_faces_selection())):
            act = QtGui.QAction(text, self, toolTip=tip)
            act.triggered.connect(fn)
            edit.addAction(act)
        specs += [("oblique", "cavalier cabinet military", "A slanted drawing view: OBLIQUE CABINET 45, CAVALIER or "
                   "MILITARY.", "Oblique Projection"),
                  (SPLIT, "splitp cutplane", "Cut a building or a model in two with a plane.", SPLIT_LABEL),
                  (NORTH, "northtool", "Say where north is (NORTH 30: degrees clockwise from the green axis).",
                   NORTH_LABEL),
                  ("onlytag", "isolatetag tagonly", "Show one tag and hide the others (ONLYTAG name).",
                   "Show Only This Tag"),
                  ("alltags", "showtags", "Show the tags again as they were before ONLYTAG.", "Show the Tags Again")]
        runs["oblique"] = self._oblique_typed
        runs[SPLIT] = lambda _t="": (self._tool_chosen(SPLIT), self.click_mode == SPLIT)[1]
        runs[NORTH] = lambda t="": self.set_north(_number(t)) if t else (self._tool_chosen(NORTH), True)[1]
        runs["onlytag"] = lambda t="": self.show_only_tag(t or self.project.current_layer)
        runs["alltags"] = lambda _t="": self.show_tags_again()
        return specs, runs

    def _b5_say(self, text, undo=True) -> bool:
        self.statusBar().showMessage(text + (" (Ctrl+Z to undo)" if undo else ""))
        return True

    def _b5_done(self, out, text) -> bool:
        self._after_model_change(select=list(out["buildings"]))
        self._set_selection(set(out["buildings"]), set(out["models"]))
        self.plotter.render()
        return self._b5_say(f"{text} {len(out['buildings']) + len(out['models'])} things")

    # ------------------------------------------------------------------ take apart
    def split_into_pieces(self) -> bool:
        bids, mids = self._selection()
        if not bids and not mids:
            self._hint("Split into Pieces: select a building or a model first")
            return False
        try:
            out = b5.split_into_pieces(self.project, bids, mids)
        except ValueError as e:
            self._hint(str(e))
            return False
        return self._b5_done(out, "Taken apart into")

    # ------------------------------------------------------------------ cut in two
    def split_at_section(self) -> bool:
        planes = list(self.project.active_section_planes())
        bids, mids = self._selection()
        if not planes:
            self._hint("Put a section plane where the cut should go first (Tools › Section)")
            return False
        if not bids and not mids:
            self._hint("Select what to cut first")
            return False
        return self._sp_do(bids, mids, planes[-1]["origin"], planes[-1]["normal"])

    def _sp_do(self, bids, mids, origin, normal) -> bool:
        try:
            out = b5.split_by_plane(self.project, bids, mids, origin, normal)
        except ValueError as e:
            self._hint(str(e))
            return False
        self._sp_show(None)
        return self._b5_done(out, "Cut into")

    def _sp_points(self, bids, mids):
        Vs = [solid_ops.mesh_of_building(self.project.building(b))[0] for b in bids]
        Vs += [self.project.model(m).world_mesh()[0] for m in mids]
        return np.vstack(Vs) if Vs else np.zeros((0, 3))

    def _sp_at(self, x, y, level=False):
        """The cut for the mouse at (x, y): through what is selected, else through the thing under the mouse."""
        hit, at = self._model_hit(x, y), self._surface_hit(x, y)
        if hit is None or at is None:
            return None
        bids, mids = (set(s) for s in self._selection())
        own = ({hit["bid"]}, set()) if hit.get("mid") is None else (set(), {hit["mid"]})
        if not (own[0] & bids or own[1] & mids):
            bids, mids = own
        bids, mids = bids - {None}, mids - {None}
        V = self._sp_points(bids, mids)
        if not len(V):
            return None
        pos, n = np.asarray(at[0], float), np.asarray(at[1], float)
        if level:
            normal = np.array([0.0, 0.0, 1.0])
        elif np.linalg.norm(n[:2]) > 0.5:  # on a wall: straight into it
            normal = np.array([-n[1], n[0], 0.0]) / np.linalg.norm(n[:2])
        else:  # on a roof: across its longer side
            side = V.max(axis=0) - V.min(axis=0)
            normal = np.array([1.0, 0.0, 0.0] if side[0] >= side[1] else [0.0, 1.0, 0.0])
        if normal[np.argmax(np.abs(normal))] < 0:
            normal = -normal
        d = V @ normal
        step, t = self._snap_step(), float(pos @ normal)
        if step:
            t = float(d.min()) + round((t - float(d.min())) / step) * step
        return {"bids": bids, "mids": mids, "normal": normal, "origin": pos + normal * (t - float(pos @ normal)),
                "lo": float(d.min()), "hi": float(d.max()), "V": V}

    def _sp_show(self, cut):
        self._sp_cut = cut
        self.plotter.remove_actor("split_plane", render=False)
        if cut is not None:
            P, _F = b5.half_space(cut["V"], cut["origin"], cut["normal"])
            c, size = P[:4].mean(axis=0), float(np.linalg.norm(cut["V"].max(axis=0) - cut["V"].min(axis=0)))
            reach = np.linalg.norm(P[0] - c)
            ring = c + (P[:4] - c) * min(1.0, 0.65 * size / reach)
            self.plotter.add_mesh(pv.PolyData(ring, [4, 0, 1, 2, 3]), color=ORANGE, opacity=0.35, lighting=False,
                                  show_edges=True, edge_color=ORANGE, pickable=False, name="split_plane", render=False,
                                  reset_camera=False)
            t = float(np.dot(cut["origin"], cut["normal"]))
            self.statusBar().showMessage(f"{t - cut['lo']:.2f} m | {cut['hi'] - t:.2f} m · click to cut · "
                                         "type how far from the end · Shift: a level cut")
        self.plotter.render()

    # ------------------------------------------------------------------ north
    def set_north(self, degrees) -> bool:
        """True north is *degrees* clockwise from the drawing's green axis (+Y). The model doesn't move."""
        if degrees is None:
            self._hint("Type degrees, such as NORTH 30")
            return False
        prj = self.project
        loc = prj.location
        if loc.epsg is not None:
            self._hint("This design has real-world coordinates: its north is known already")
            return False
        north = (-float(degrees)) % 360.0
        if loc.is_set:
            prj.set_location(lat=loc.lat, lon=loc.lon, elevation=loc.elevation, north=north)
        else:
            panel_data.put(prj, north=north or None)
        self._no_from = None
        self._cancel_drawing()
        self.apply_sun()
        self.plotter.render()
        return self._b5_say(f"North is {float(degrees) % 360.0:g}° clockwise from the green axis", undo=not loc.is_set)

    def _no_aim(self, x, y):
        """(end point, degrees clockwise from +Y) of the line from the first point to the mouse."""
        p = self._ground_point(x, y)
        if p is None or self._no_from is None:
            return None
        d = np.asarray(p, float)[:2] - self._no_from[:2]
        if np.linalg.norm(d) < 1e-6:
            return None
        a = float(np.degrees(np.arctan2(d[0], d[1]))) % 360.0
        if abs(a - round(a / 15.0) * 15.0) < 3.0:
            a = round(a / 15.0) * 15.0
        else:
            a = round(a, 1)
        r = np.radians(a)
        return self._no_from + np.linalg.norm(d) * np.array([np.sin(r), np.cos(r), 0.0]), a % 360.0

    # ------------------------------------------------------------------ slanted views
    def _oblique_typed(self, text="") -> bool:
        words = str(text).lower().replace("°", "").split() or ["cabinet", "45"]
        name = next((n for n in b5.OBLIQUE if all(w in n.lower().replace("°", "") for w in words)), None)
        if name is None:
            self._hint("Type OBLIQUE CAVALIER, OBLIQUE CABINET 30, 45 or 60, or OBLIQUE MILITARY")
            return False
        return self.set_oblique(name)

    def set_oblique(self, name) -> bool:
        view, turn, _slant, _length = b5.OBLIQUE[name]
        self._oblique_off()
        self.set_parallel_projection(True)
        self.standard_view(view)
        cam = self._main_camera()
        if turn:
            cam.Roll(turn)
        # a hair off straight, towards the sides that show: walls exactly edge-on to the camera are shaded in speckles
        hair = 0.05 if view == "Front" else -0.05
        cam.Elevation(hair)
        if view == "Front":
            cam.Azimuth(hair)
        self._ob_look = np.array(cam.GetDirectionOfProjection())
        cam.SetViewShear(*b5.oblique_shear(name), 1.0)
        self._ob_slant = -np.array(cam.GetViewPlaneNormal())
        cam.SetParallelScale(cam.GetParallelScale() * 1.3)  # room for the depth lines
        ren = self.main_view.renderer
        self._ob_camera, self._ob_ren = cam, ren
        self._ob_watch = ren.AddObserver("StartEvent", lambda *_: self._oblique_check())
        self.plotter.render()
        return self._b5_say(f"{name}: sizes read true · turn the view to leave it", False)

    def _oblique_check(self):
        """Before each picture: turning the view ends the slant; moving it or zooming keeps it. (Not at every change of
        the camera: a pan moves its two points one after the other.)"""
        cam = self._ob_camera
        if cam is None:
            return
        look = np.array(cam.GetDirectionOfProjection())
        if cam.GetParallelProjection() and np.abs(look - self._ob_look).max() < 1e-4:
            return
        if cam.GetParallelProjection() and np.abs(look - self._ob_slant).max() < 1e-4:
            # VTK's own fit puts the camera back along the slanted line: stand it straight in front again
            cam.SetPosition(*(np.array(cam.GetFocalPoint()) - self._ob_look * cam.GetDistance()))
            self._ob_ren.ResetCameraClippingRange()
            return
        self._oblique_off()

    def _oblique_off(self):
        cam, self._ob_camera = self._ob_camera, None
        if cam is not None:
            self._ob_ren.RemoveObserver(self._ob_watch)
            cam.SetViewShear(0.0, 0.0, 1.0)

    # ------------------------------------------------------------------ the tools' hooks
    def _su_tools_mode_changed(self, mode):
        super()._su_tools_mode_changed(mode)
        self._no_from = None
        if self._sp_cut is not None:
            self._sp_show(None)

    def _tool_busy(self) -> bool:
        return bool(super()._tool_busy() or self._no_from is not None)

    def _cad_click(self, x, y, ctrl=False) -> bool:
        if super()._cad_click(x, y, ctrl):
            return True
        if self.click_mode == SPLIT:
            level = bool(QtWidgets.QApplication.keyboardModifiers() & Qt.ShiftModifier)
            cut = self._sp_at(x, y, level)
            if cut is None:
                self._hint("Point at a building or a model to cut it")
            else:
                self._sp_do(cut["bids"], cut["mids"], cut["origin"], cut["normal"])
            return True
        if self.click_mode == NORTH:
            if self._no_from is None:
                p = self._ground_point(x, y)
                if p is not None:
                    self._no_from = np.asarray(p, float).copy()
                    self._hint("Now click where north is, or type degrees")
            else:
                aim = self._no_aim(x, y)
                if aim is not None:
                    self.set_north(aim[1])
            return True
        return False

    def _su_draw_move(self, x, y) -> bool:
        if self.click_mode == SPLIT:
            self._sp_show(self._sp_at(x, y, bool(QtWidgets.QApplication.keyboardModifiers() & Qt.ShiftModifier)))
            return True
        if self.click_mode == NORTH:
            aim = self._no_aim(x, y)
            if aim is not None:
                tip, a = aim
                d = tip - self._no_from
                side = np.array([-d[1], d[0], 0.0]) * 0.08
                line = np.array([self._no_from, tip, tip - d * 0.15 + side, tip, tip - d * 0.15 - side])
                self._show_preview([line], [tip], [f"N {a:g}°"])
            return True
        return super()._su_draw_move(x, y)

    def _su_draw_typed(self, text) -> bool:
        if self.click_mode == NORTH:
            v = _number(text)
            return v is not None and self.set_north(v)
        if self.click_mode == SPLIT:
            v, cut = _number(text), self._sp_cut
            if v is None:
                return False
            if cut is None:
                self._hint("Point at what to cut first, then type how far from its end")
                return True
            n = cut["normal"]
            at = cut["origin"] + n * (cut["lo"] + v - float(cut["origin"] @ n))
            return self._sp_do(cut["bids"], cut["mids"], at, n) or True
        return super()._su_draw_typed(text)

    # ------------------------------------------------------------------ 3D Text, changed later
    def place_3d_text(self, pos, normal, screen_right=(1.0, 0.0, 0.0), settings=None):
        m = super().place_3d_text(pos, normal, screen_right, settings)
        if m is not None:
            from .sketchup_tools import TEXT_DEFAULTS

            right, up = text_axes(normal, screen_right)
            s = dict(TEXT_DEFAULTS, **(settings or self.t3d))
            lift = 0.005 if float(s["depth"]) <= 0 else 0.0  # (as place_3d_text: back flush, flat just off)
            b5.remember_text(self.project, m.id, s, np.asarray(pos, float) + np.cross(right, up) * lift, right, up)
        return m

    def edit_3d_text(self, settings=None) -> bool:
        """Change the selected 3D Text; *settings* {"text": …} without the box."""
        _bids, mids = self._selection()
        mid = next(iter(mids)) if len(mids) == 1 else None
        old = None if mid is None else b5.text_of(self.project, mid)
        if old is None:
            self._hint("Select one 3D Text first" if mid is None or self.project.model(mid).source != "3dtext" else
                       "This 3D Text was made before it could be changed: place it again with the 3D Text tool")
            return False
        if settings is None:
            dlg = Text3DDialog(self, old)
            for b in dlg.findChildren(QtWidgets.QPushButton):
                if b.text() == "Place":
                    b.setText("Change")
            if dlg.exec() != QtWidgets.QDialog.Accepted:
                return False
            settings = dlg.settings()
        try:
            b5.retext(self.project, mid, settings)
        except ValueError as e:
            self._hint(str(e))
            return False
        m = self.project.model(mid)
        if m.name == b5.text_name(old["text"]):
            m.name = b5.text_name(settings.get("text", old["text"]))
        self._after_model_change()
        self._set_selection(set(), {mid})
        self.plotter.render()
        return self._b5_say("3D Text changed")

    # ------------------------------------------------------------------ one tag only
    def _tags_shown(self, shown: dict, text) -> bool:
        prj = self.project
        if all(lay.visible == shown.get(lay.name, lay.visible) for lay in prj.layers):
            return False
        prj.checkpoint()
        for lay in prj.layers:
            lay.visible = bool(shown.get(lay.name, lay.visible))
        self._layers_changed(text)
        return True

    def show_only_tag(self, name) -> bool:
        prj = self.project
        tag = next((lay.name for lay in prj.layers if lay.name.lower() == str(name).strip().lower()), None)
        if tag is None:
            self._hint(f"There is no tag called {name}")
            return False
        before = {lay.name: lay.visible for lay in prj.layers}
        if not self._tags_shown({n: n == tag for n in before}, f"Only tag {tag} shows"):
            return False
        if self._tags_before is None:
            self._tags_before = before
        return True

    def show_tags_again(self) -> bool:
        before, self._tags_before = self._tags_before, None
        shown = {lay.name: (before or {}).get(lay.name, True) for lay in self.project.layers}
        return self._tags_shown(shown, "The tags show as before" if before else "All tags show")

    def layer_menu_for(self, item) -> QtWidgets.QMenu:
        menu = super().layer_menu_for(item)
        name = item.data(0, Qt.UserRole) if item is not None else None
        if isinstance(name, str) and self.project.layer(name) is not None:
            menu.addSeparator()
            menu.addAction("Show only this tag", lambda: self.show_only_tag(name))
            menu.addAction("Show the tags as before" if self._tags_before else "Show all tags", self.show_tags_again)
        return menu

    # ------------------------------------------------------------------ templates, a second window, part of a design
    def templates_folder(self) -> Path:
        return store.app_data_dir() / "templates"

    def save_template(self, name=None) -> bool:
        if name is None:
            name, ok = QtWidgets.QInputDialog.getText(self, "Save as template", "Name of the template:",
                                                      text=self.project.title or "")
            if not ok:
                return False
        try:
            path = b5.template_file(self.templates_folder(), name)
        except ValueError as e:
            self._hint(str(e))
            return False
        if path.exists() and not self.synchronous and QtWidgets.QMessageBox.question(
                self, "Save as template", f"There is a template called “{path.stem}” already. Replace it?",
        ) != QtWidgets.QMessageBox.Yes:
            return False
        self.project.snapshot().save(path)  # a copy: the design itself still counts as not saved
        return self._b5_say(f"Template “{path.stem}” saved · File › New from template starts a design from it", False)

    def new_from_template(self, name=None) -> bool:
        from ..project import Project

        folder = self.templates_folder()
        if name is None:
            if not b5.templates(folder):
                self._hint("There are no templates yet: File › Save as template keeps this design as one")
                return False
            dlg = TemplateDialog(self, folder)
            if dlg.exec() != QtWidgets.QDialog.Accepted or not dlg.path():
                return False
            path = Path(dlg.path())
        else:
            path = b5.template_file(folder, name)
            if not path.exists():
                self._hint(f"There is no template called {name}")
                return False
        if not self._may_close("a new model"):
            return False

        def opened(prj):
            prj.file_path = None  # Save asks for a name: the template stays as it is
            self._project_opened(prj, None)
            self.top_bar.set_file_name("Untitled design")
            self._b5_say(f"A new design from “{path.stem}”", False)

        self.run_task("Opening the template…", lambda: Project.open(path), opened)
        return True

    def new_window(self) -> bool:
        from . import updatechip

        package = Path(__file__).resolve().parents[1]
        exe = next((d / updatechip.EXE for d in package.parents if (d / updatechip.EXE).is_file()), None)
        ok = updatechip.start_detached(exe) if exe is not None else updatechip.start_detached(
            Path(sys.executable), "-m", package.name, cwd=package.parent)
        return self._b5_say("A second window is opening…" if ok else "The second window could not be opened", False) and ok

    def save_selection(self, path=None) -> bool:
        if not self._has_selection():
            self._hint("Select the buildings or models to save first")
            return False
        if path is None:
            path, _f = QtWidgets.QFileDialog.getSaveFileName(self, "Save the selection as a design", "part.ptsm",
                                                             "PostTerra project (*.ptsm)")
            if not path:
                return False
        path = Path(path)
        path = path if path.suffix.lower() == ".ptsm" else path.with_name(path.name + ".ptsm")
        part = self._fx_selected_project()
        part.source = None  # the scan stays with the whole design
        n = len(part.buildings) + len(part.models)
        self.run_task(f"Saving {path.name}…", lambda: part.save(path),
                      lambda _r: self._b5_say(f"Saved {n} selected thing{'' if n == 1 else 's'} as {path.name}", False))
        return True


