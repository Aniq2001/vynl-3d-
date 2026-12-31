"""How the 3D view looks, for the main window: soft shading in corners, a watermark, saved looks and colour by tag (View
> Looks). Nothing here changes the design's shapes or materials.

* **Soft shading in corners** (soft_shading.py): off at the start; never drawn at the Low graphics quality, and back by
  itself when the quality goes up again. Turned off, the view draws exactly as before.
* **Watermark** (view_mark.py): a text or a picture in a corner of the 3D view, so also on pictures saved of it.
* **Saved looks** (saved_looks.py): the face style, edges, colours, lighting, fog, shadows, shading and watermark under
  a name, kept for this user. "Back to the look before" takes the last one back.
* **Colour by tag**: buildings and models in the colour of their tag. The actors are painted after each redraw and get
  their own look back before the next one, so the rest of the app never notices.

The boxes are in ui/looks_boxes.py.
"""
from __future__ import annotations

import dataclasses

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt
from vtkmodules.util.numpy_support import numpy_to_vtk
from vtkmodules.vtkRenderingCore import vtkProperty

from .. import group_tags, saved_looks, soft_shading, view_mark
from . import graphics, store
from .redraw import one_redraw

SETTING = "looks/saved"
TAG_ARRAY = "tag_rgb"
MAX_BACK = 20


def _short(text, n=60):
    text = str(text)
    return text if len(text) <= n else text[: n - 1] + "…"


class LooksPart:
    """Part of MoreLooks (ui/more_looks.py)."""

    _ml_base_style = None
    _ml_colours = None  # the look's own colours (saved_looks.COLOURS), None: the theme's
    _ml_by_tag = False

    # ---- the view's colours: the theme's, with the look's own on top
    @property
    def view_style(self):
        base = self._ml_base_style
        if base is None:
            raise AttributeError("view_style")
        own = self._ml_colours
        if not own:
            return base
        key = (id(base), tuple(sorted((k, v) for k, v in own.items() if v)))
        if getattr(self, "_ml_style_key", None) != key:
            new = {}
            if own.get("bottom"):
                top = own.get("top") or own["bottom"]
                new.update(bg=own["bottom"], sky_bottom=own["bottom"], bg_top=top, sky_top=top)
            for mine, name in (("ground", "ground"), ("grid", "grid"), ("edges", "outline")):
                if own.get(mine):
                    new[name] = own[mine]
            self._ml_style, self._ml_style_key = dataclasses.replace(base, **new), key
        return self._ml_style

    @view_style.setter
    def view_style(self, style):
        self._ml_base_style = style

    # ---- start
    def _ml_looks_setup(self):
        self._ml_shade = soft_shading.SoftShading()
        self._ml_shade_want = False
        self._ml_shade_strength = soft_shading.DEFAULT_STRENGTH
        self._ml_shade_size = None
        self._ml_shade_tag = None
        self._ml_mark = view_mark.ViewMark(self.main_view.renderer)
        self._ml_back: list[dict] = []
        self._ml_painted: list = []
        self._ml_book = saved_looks.LookBook(
            lambda: store.settings().value(SETTING, "", type=str), self._ml_keep_looks)
        self._ml_hook("_render_model_now", self._ml_draw_model)
        self._ml_hook("apply_ui_theme", self._ml_dress)
        self._ml_hook("_style_colour", self._ml_face_colour)
        self._ml_hook("_edge_colour_hex", self._ml_edge_colour)
        self._ml_hook("set_graphics_quality", self._ml_quality)
        self._ml_hook("set_view_count", self._ml_quality)  # a new view gets the shading from its first frame on

    def _ml_hook(self, name, mine):
        """From now on ``self.name(...)`` runs ``mine(the usual one, ...)``: on this window only, as ui/redraw.py
        does."""
        usual = getattr(self, name)
        setattr(self, name, lambda *a, **k: mine(usual, *a, **k))

    def _ml_keep_looks(self, text):
        s = store.settings()
        s.setValue(SETTING, text)
        s.sync()

    def _ml_looks_menu(self, menu):
        def add(text, tip, fn, check=False):
            act = QtGui.QAction(text, self, checkable=check, toolTip=tip)
            act.triggered.connect(fn)
            menu.addAction(act)
            return act

        self._ml_shade_act = add("Soft shading in corners", "Darkens corners and the places where things meet, as "
                                 "soft daylight does", lambda on: self.show_soft_shading(on), True)
        add("Soft shading strength…", "How dark the corners get", lambda: self._ml_strength_box())
        self._ml_tag_act = add("Colour by tag", "Buildings and models in the colour of their tag; their materials stay "
                               "as they are", lambda on: self.show_tag_colours(on), True)
        add("Watermark…", "A text or a logo in a corner of the 3D view and on the pictures you save of it",
            lambda: self._ml_mark_box())
        menu.addSeparator()
        self._ml_saved_menu = menu.addMenu("Saved looks")
        self._ml_saved_menu.setToolTipsVisible(True)
        add("Save this look…", "Keep how the view looks now under a name", lambda: self._ml_save_box())
        add("Manage looks…", "Use, change, rename or delete your looks", lambda: self._ml_manage_box())
        self._ml_back_act = add("Back to the look before", "Takes back the last look you used",
                                lambda: self.look_back())
        self._ml_back_act.setEnabled(False)
        self._ml_fill_saved()

    def _ml_fill_saved(self):
        menu = self._ml_saved_menu
        for act in menu.actions():
            menu.removeAction(act)
            act.deleteLater()
        for name in self._ml_book.names():
            act = QtGui.QAction(name.replace("&", "&&"), menu, toolTip="Comes with the app" if name in
                                saved_looks.READY else "One of your looks")
            act.triggered.connect(lambda _=False, n=name: self._ml_try(self.use_look, n))
            menu.addAction(act)

    def _ml_say(self, text):
        self.statusBar().showMessage(text, 10000)
        if hasattr(self, "cmd_bar"):
            self.cmd_bar.log(text)

    def _ml_try(self, fn, *args):
        """Run *fn*; what went wrong is said in the status row instead of a box."""
        try:
            return fn(*args)
        except (saved_looks.LookError, view_mark.MarkError) as e:
            self._ml_say(str(e))
            return None

    # ------------------------------------------------------------------ soft shading
    def show_soft_shading(self, on=True, strength=None) -> bool:
        """Turn the soft shading on or off (and set its strength, 5 to 100). True when it is drawn now."""
        if strength is not None:
            self._ml_shade_strength = soft_shading.clean_strength(strength)
        on = bool(on)
        if on:
            can, why = soft_shading.works()
            if not can:
                on = False
                self._ml_say("This computer's graphics cannot draw the soft shading, so it stays off"
                             + (f" ({_short(why)})." if why else "."))
        was, self._ml_shade_want = self._ml_shade_want, on
        self._ml_shade_act.setChecked(on)
        self._ml_shade_size = None
        self._ml_shade_sync()
        if on and not self._ml_shade.active:
            self._ml_say("Soft shading is not drawn at the Low graphics quality. It starts when you choose Balanced or "
                         "High in View > Graphics quality.")
        elif on:
            self._ml_say(f"Soft shading in corners: on, strength {self._ml_shade_strength}")
        elif was:
            self._ml_say("Soft shading in corners: off")
        self.plotter.render()
        return self._ml_shade.active

    def _ml_shade_sync(self, *_):
        """The shading on the 3D views there are now (called before every frame while it is wanted)."""
        want = self._ml_shade_want and graphics.current().level != "low"
        win = self.plotter.ren_win
        if want:
            if self._ml_shade_size is None:
                b = np.asarray(self._content_bounds(), float)
                d = float(np.linalg.norm(b[1::2] - b[::2])) if b.size == 6 and np.all(np.isfinite(b)) else 0.0
                self._ml_shade_size = d if d > 0 else 20.0
            try:
                self._ml_shade.apply([v.renderer for v in self.order if not self._is_plan(v)],
                                     self._ml_shade_strength, self._ml_shade_size)
            except Exception as e:  # noqa: BLE001 - a driver that gives up: the view goes on without it
                self._ml_shade_want = want = False
                self._ml_shade.off()
                self._ml_shade_act.setChecked(False)
                self._ml_say(f"The soft shading stopped working and was turned off ({_short(e)}).")
        elif self._ml_shade.active:
            self._ml_shade.off()
        if want and self._ml_shade_tag is None:
            self._ml_shade_tag = win.AddObserver("StartEvent", self._ml_shade_sync, 10.0)
        elif not want and self._ml_shade_tag is not None:
            win.RemoveObserver(self._ml_shade_tag)
            self._ml_shade_tag = None

    def _ml_quality(self, usual, *args, **kwargs):
        out = usual(*args, **kwargs)
        if self._ml_shade_want:
            self._ml_shade_sync()
            self.plotter.render()
        return out

    # ------------------------------------------------------------------ watermark
    def show_watermark(self, mark):
        """Put a watermark on the 3D view (a dict as in view_mark.clean_mark, or just its text), or take it off
        (None). Raises MarkError when it cannot be shown; the one there before stays then."""
        if isinstance(mark, str):
            mark = {**(self._ml_mark.mark or {}), "kind": "text", "text": mark}
        self._ml_mark.show(mark)
        self._sync_view_props()
        self.plotter.render()

    # ------------------------------------------------------------------ colour by tag
    def show_tag_colours(self, on=True):
        """Draw buildings and models in their tag's colour (True), or as they are (False)."""
        self._ml_by_tag = bool(on)
        self._ml_tag_act.setChecked(self._ml_by_tag)
        self.render_model()
        self._ml_say("Colour by tag: on. The materials stay as they are" if self._ml_by_tag else "Colour by tag: off")

    def _ml_draw_model(self, usual, *args, **kwargs):
        with one_redraw(self):
            self._ml_unpaint()
            out = usual(*args, **kwargs)
            self._ml_shade_size = None
            if self._ml_by_tag:
                self._ml_paint()
        return out

    def _ml_paint(self):
        from ..pbr_materials import reset_vtk_property_default

        prj = self.project
        colours = {lay.name: np.array(tuple(lay.color)[:3], np.uint8) for lay in prj.layers}
        tag_b, tag_m = group_tags.shown(prj)
        of_b = {i: colours.get(t) for i, t in tag_b.items()}
        of_m = {i: colours.get(t) for i, t in tag_m.items()}
        for actor, o in zip(self.model_actors, self.model_objs):
            cells = None
            if getattr(o, "model_id", None) is not None:
                rgb = of_m.get(o.model_id)
            elif o.building_ids is not None and len(o.building_ids):
                ids, at = np.unique(np.asarray(o.building_ids), return_inverse=True)
                each = [of_b.get(int(i)) for i in ids]
                if all(c is None for c in each):
                    continue
                each = np.array([(200, 200, 200) if c is None else c for c in each], np.uint8)
                rgb = each[0]
                if len(np.unique(each, axis=0)) > 1:
                    cells = each[at.reshape(-1)]
            else:
                rgb = None  # the scan itself has no tag
            if rgb is None:
                continue
            prop, mapper = actor.GetProperty(), actor.GetMapper()
            data = mapper.GetInput()
            if cells is not None and data.GetNumberOfCells() != len(cells):
                continue
            kept = vtkProperty()
            kept.DeepCopy(prop)
            self._ml_painted.append((actor, kept, actor.GetTexture(), mapper, mapper.GetScalarVisibility(),
                                     data if cells is not None else None))
            see = prop.GetOpacity()
            actor.SetTexture(None)
            reset_vtk_property_default(prop)
            prop.SetOpacity(see)
            prop.SetColor(*(rgb / 255.0 if cells is None else (1.0, 1.0, 1.0)))
            if cells is not None:
                arr = numpy_to_vtk(cells, deep=True)
                arr.SetName(TAG_ARRAY)
                data.GetCellData().SetScalars(arr)
                mapper.SetScalarModeToUseCellData()
                mapper.SetColorModeToDirectScalars()
                mapper.SetScalarVisibility(True)

    def _ml_unpaint(self):
        for actor, kept, texture, mapper, seen, data in self._ml_painted:
            actor.GetProperty().DeepCopy(kept)
            actor.SetTexture(texture)
            if data is not None:
                data.GetCellData().RemoveArray(TAG_ARRAY)
                mapper.SetScalarModeToDefault()
                mapper.SetColorModeToDefault()
                mapper.SetScalarVisibility(seen)
        self._ml_painted = []

    # ------------------------------------------------------------------ looks
    def look_now(self) -> dict:
        """How the view looks now, as saved_looks keeps it."""
        return saved_looks.clean_look({
            "face_style": self.face_style, "edges": self.show_outlines.isChecked(), "back_edges": self.back_edges,
            "colours": self._ml_colours or {}, "lighting": self.project.lighting_preset, "fog": self.fog_settings(),
            "shadows": self.sun_on.isChecked(),
            "soft_shading": {"on": self._ml_shade_want, "strength": self._ml_shade_strength},
            "mark": self._ml_mark.mark, "lines": self.edge_look()})

    def put_look(self, look) -> str:
        """Draw the view this way. Returns what could not be done ("" when all was)."""
        look, now, left = saved_looks.clean_look(look), self.look_now(), ""
        colours = look["colours"] if any(look["colours"].values()) else None
        with one_redraw(self):
            self._ml_colours = colours
            if look["lighting"] != now["lighting"]:
                self.apply_lighting_preset(look["lighting"], render=False)
            if look["fog"] != now["fog"]:
                f = look["fog"]
                self.set_fog(f["enabled"], start=f["start"], end=f["end"], use_bg=f["use_bg"], color=f["color"])
            self._ml_backgrounds()
            if self.show_outlines.isChecked() != look["edges"]:
                self.show_outlines.setChecked(look["edges"])
            if self.back_edges != look["back_edges"]:
                self.set_back_edges(look["back_edges"])
            if self.sun_on.isChecked() != look["shadows"]:
                self.sun_on.setChecked(look["shadows"])
            self.set_face_style(look["face_style"])  # draws the model, the ground and the edges again
            try:
                self._ml_mark.show(look["mark"])
            except view_mark.MarkError as e:
                self._ml_mark.clear()
                left = f"The watermark is left out: {e}"
            self._sync_view_props()
            if look["lines"] != now["lines"]:
                self.set_edge_look(**look["lines"])
            shade = look["soft_shading"]
            if shade != now["soft_shading"]:
                self.show_soft_shading(shade["on"], shade["strength"])
        return left

    def _ml_backgrounds(self):
        """The backgrounds in the colours of the theme or the look, with fog and lighting on top as the app does it."""
        if self.is_presenting:
            return
        vs = self.view_style
        self.plotter.set_background(vs.bg, top=vs.bg_top)
        for v in self.extra_views:
            self._renderer_colours(v.renderer, plan=self._is_plan(v))
        self._render_draw_axes()  # brighter on a dark background (ui/scene_axes.py)
        self._supro_apply_fog()
        if self.project.lighting_preset != "Daylight":
            self.sync_scene_lighting(render=False)

    def _ml_dress(self, usual, *args, **kwargs):
        """Another theme: what the look has colours of its own for keeps them."""
        with one_redraw(self):
            out = usual(*args, **kwargs)
            if self._ml_colours:
                self._ml_backgrounds()
        return out

    def _ml_face_colour(self, usual, o):
        own = (self._ml_colours or {}).get("faces")
        if own and self.face_style in ("hidden", "mono"):
            return tuple(QtGui.QColor(own).getRgbF()[:3])
        return usual(o)

    def _ml_edge_colour(self, usual, default):
        return (self._ml_colours or {}).get("edges") or usual(default)

    def use_look(self, name) -> str:
        """Use a saved look by name. Raises LookError when there is none."""
        look, found = self._ml_book.get(name), self._ml_book.find(name)
        self._ml_remember()
        left = self.put_look(look)
        self._ml_say(f"Look: {found}. " + (left or "View > Looks > Back to the look before takes it back."))
        return found

    def _ml_remember(self):
        self._ml_back = [*self._ml_back, self.look_now()][-MAX_BACK:]
        self._ml_back_act.setEnabled(True)

    def look_back(self) -> bool:
        """Take back the last look used (its undo)."""
        if not self._ml_back:
            self._ml_say("There is no earlier look to go back to.")
            return False
        self.put_look(self._ml_back.pop())
        self._ml_back_act.setEnabled(bool(self._ml_back))
        self._ml_say("The look before is back")
        return True

    def save_look(self, name) -> str:
        """Keep how the view looks now under a new name."""
        name = self._ml_book.add(name, self.look_now())
        self._ml_fill_saved()
        self._ml_say(f"Look saved: {name}")
        return name

    # ------------------------------------------------------------------ boxes
    def _ml_strength_box(self):
        was = self._ml_shade_strength, self._ml_shade_want
        box = QtWidgets.QDialog(self)
        box.setWindowTitle("Soft shading strength")
        lay = QtWidgets.QVBoxLayout(box)
        label = QtWidgets.QLabel(f"Strength: {was[0]}")
        bar = QtWidgets.QSlider(Qt.Horizontal, minimum=5, maximum=100, value=was[0])
        bar.setMinimumWidth(280)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        buttons.accepted.connect(box.accept)
        buttons.rejected.connect(box.reject)
        for w in (label, bar, buttons):
            lay.addWidget(w)
        wait = QtCore.QTimer(box, singleShot=True, interval=60)
        wait.timeout.connect(lambda: self.show_soft_shading(True, bar.value()))
        bar.valueChanged.connect(lambda v: (label.setText(f"Strength: {v}"), wait.start()))
        done = box.exec()
        wait.stop()
        if done == QtWidgets.QDialog.Accepted:
            self.show_soft_shading(True, bar.value())
        else:
            self.show_soft_shading(was[1], was[0])
        box.deleteLater()

    def _ml_mark_box(self):
        from .looks_boxes import MarkBox

        box = MarkBox(self, self._ml_mark.mark)
        box.exec()
        box.deleteLater()

    def _ml_manage_box(self):
        from .looks_boxes import LooksBox

        box = LooksBox(self)
        box.exec()
        box.deleteLater()

    def _ml_save_box(self):
        text = ""
        while True:
            text, ok = QtWidgets.QInputDialog.getText(self, "Save this look", "Name of the look", text=text)
            if not ok:
                return None
            try:
                return self.save_look(text)
            except saved_looks.LookError as e:
                QtWidgets.QMessageBox.information(self, "Save this look", str(e))

    # ------------------------------------------------------------------ typed commands
    def _ml_cmd_occlusion(self, text=""):
        word = str(text).strip().lower()
        if word in ("", "toggle"):
            self.show_soft_shading(not self._ml_shade_want)
        elif word in ("on", "off"):
            self.show_soft_shading(word == "on")
        else:
            try:
                value = float(word.rstrip("%"))
            except ValueError:
                value = -1.0
            if not 5 <= value <= 100:
                return self._ml_say("Type OCCLUSION on, off, or a strength from 5 to 100.")
            self.show_soft_shading(True, value)

    def _ml_cmd_watermark(self, text=""):
        text = str(text).strip()
        if not text:
            return self._ml_mark_box()
        if text.lower() in ("off", "none"):
            self.show_watermark(None)
            return self._ml_say("Watermark: off")
        self._ml_try(self.show_watermark, text)
        if self._ml_mark.mark is not None:
            self._ml_say("Watermark: on. WATERMARK off takes it away")

    def _ml_cmd_savedlook(self, text=""):
        text = str(text).strip()
        head, _sp, rest = text.partition(" ")
        if not text:
            return self._ml_say("Looks: " + ", ".join(self._ml_book.names())
                                + ". Type SAVEDLOOK and a name, SAVEDLOOK save and a new name, or SAVEDLOOK back.")
        if self._ml_book.find(text) is None and head.lower() == "save":
            return self._ml_try(self.save_look, rest)
        if self._ml_book.find(text) is None and text.lower() in ("back", "undo"):
            return self.look_back()
        return self._ml_try(self.use_look, text)

    def _ml_cmd_colortag(self, text=""):
        word = str(text).strip().lower()
        if word not in ("", "on", "off"):
            return self._ml_say("Type COLORTAG on or COLORTAG off.")
        self.show_tag_colours(not self._ml_by_tag if not word else word == "on")
