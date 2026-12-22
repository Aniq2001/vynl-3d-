"""The sun's shadow on everything, for the main window (view_shade.py). A part of MoreRealism (ui/more_realism.py).

Sun and shadows on: the ground shadow is drawn at once, as before. A moment after the last change the sun's picture of
the design is made and the shadow falls on walls, roofs, models and the ground instead; the ground shadow is hidden
then. Nothing of this runs while the view turns. At the Low graphics quality, on a graphics card that cannot do it, in
a design with too many triangles, or with the choice turned off, the ground shadow stays."""
from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import realism, view_shade
from . import graphics

WAIT_MS = 180
REST_MS = 5 * 60_000  # the shadow is off this long: its hidden window goes (over 100 MB; 2 s to make again)
GLASS_BELOW = 0.7  # more see-through than this: it throws no shadow


def _place(actor):
    m = actor.GetMatrix()
    return None if m.IsIdentity() else tuple(m.GetElement(i, j) for i in range(3) for j in range(4))


class SunShadowPart:
    _rl_sun_map = None
    _rl_sun_key = None  # what the sun's picture shows now
    _rl_sun_said = False

    def _rl_shadow_setup(self):
        self._rl_shadow_timer = QtCore.QTimer(self, singleShot=True, interval=WAIT_MS,
                                              timeout=self._rl_shadow_make)
        self._rl_sun_rest = QtCore.QTimer(self, singleShot=True, interval=REST_MS, timeout=self._rl_sun_drop)
        self._ml_hook("render_shadows", self._rl_render_shadows)
        self._ml_hook("_apply_section", self._rl_after_section)
        self._ml_hook("sync_scene_lighting", self._rl_after_lights)  # the sun switched off ends here
        self._ml_hook("set_graphics_quality", self._rl_shadow_quality)

    def shadow_settings(self) -> dict:
        return realism.clean_shadow(realism.get(self.project).get("shadow"))

    def set_shadow_look(self, everywhere=None, strength=None):
        """Let the shadow fall on everything (or only on the ground), and how dark it is (0 to 100 %)."""
        now = self.shadow_settings()
        new = realism.clean_shadow({"everywhere": now["everywhere"] if everywhere is None else bool(everywhere),
                                    "strength": now["strength"] if strength is None else strength})
        if new != now:
            realism.put(self.project, shadow=new)
        self._rl_shadow_act.setChecked(new["everywhere"])
        self._rl_shadow_due()
        self.plotter.render()
        return new

    def set_casts_shadow(self, on: bool, buildings=None, models=None) -> bool:
        """Whether the selection throws a shadow."""
        if buildings is None and models is None:
            buildings, models = self._selection()
        keys = {f"building:{int(b)}" for b in buildings or ()} | {f"model:{int(m)}" for m in models or ()}
        if not keys:
            self._rl_say("Select the buildings or models first")
            return False
        off = set(realism.get(self.project).get("no_cast", ()))
        realism.put(self.project, no_cast=sorted(off - keys if on else off | keys) or None)
        self._rl_shadow_due()
        self.plotter.render()
        self._rl_say("They throw a shadow again" if on else
                     "They throw no shadow now (with the shadow on everything) · Ctrl+Z to undo")
        return True

    # ---- when
    def _rl_shadow_wanted(self) -> bool:
        return bool(self._shadows_on and getattr(self, "_sun_vec", None) is not None
                    and graphics.current().level != "low" and self.model_actors
                    and self.shadow_settings()["everywhere"])

    def _rl_render_shadows(self, usual, *args, **kwargs):
        out = usual(*args, **kwargs)
        self._rl_shadow_due()
        return out

    def _rl_after_lights(self, usual, *args, **kwargs):
        out = usual(*args, **kwargs)
        if not self._shadows_on:
            self._rl_shadow_due()
        return out

    def _rl_after_section(self, usual, *args, **kwargs):
        out = usual(*args, **kwargs)
        if self._rl_sun_key is not None:
            self._rl_shadow_due()
        return out

    def _rl_shadow_quality(self, usual, *args, **kwargs):
        out = usual(*args, **kwargs)
        self._rl_shadow_due()
        return out

    def _rl_shadow_state(self) -> tuple:
        """What the sun sees now, cheaply."""
        vec = self._sun_vec
        rows = []
        for a in self.model_actors:
            m = a.GetMapper()
            data, planes = m.GetInput(), m.GetClippingPlanes()
            rows.append((a.__this__, _place(a),
                         data.GetMTime() if data is not None else 0,
                         tuple((planes.GetItem(i).GetOrigin(), planes.GetItem(i).GetNormal())
                               for i in range(planes.GetNumberOfItems())) if planes is not None else ()))
        return (tuple(round(float(c), 4) for c in vec), tuple(rows),
                tuple(realism.get(self.project).get("no_cast", ())))

    def _rl_shadow_due(self):
        """Something that the shadow shows may have changed."""
        if not self._rl_shadow_wanted():
            self._rl_shadow_timer.stop()
            self._rl_shadow_plain()
            if self._rl_sun_map is not None and not self._rl_sun_rest.isActive():
                self._rl_sun_rest.start()  # not at once: on again soon, it is there without waiting
            return
        if self._rl_sun_key is not None and self._rl_sun_key == self._rl_shadow_state():
            self._rl_shadow_show()
            return
        self._rl_shadow_plain()
        if self.synchronous:
            self._rl_shadow_make()
        else:
            self._rl_shadow_timer.start()

    def _rl_sun_forget(self):
        """The sun's picture goes (another design is opened). Its hidden window, slow to make, stays for the next."""
        self._rl_sun_key = None
        sun = self._rl_sun_map
        if sun is None or sun.texture is None:
            return
        self._rl_shadow_plain()
        window = self.plotter.render_window
        if window is not None:
            window.MakeCurrent()  # the picture is on the graphics card for this window
            sun.texture.ReleaseGraphicsResources(window)
        sun.texture = None

    def _rl_sun_drop(self):
        """The shadow has been off for a while: the sun's picture and its hidden window go."""
        self._rl_sun_rest.stop()
        self._rl_sun_forget()
        sun, self._rl_sun_map = self._rl_sun_map, None
        if sun is not None:
            sun.close()

    def _rl_shadow_plain(self):
        """Only the ground shadow."""
        shade = getattr(self, "_view_shade", None)
        if shade is not None and shade.sun_map is not None:
            shade.set_shadow(None)
        self._rl_ground_shadow(True)

    def _rl_ground_shadow(self, on):
        if getattr(self, "_shadow_actor", None) is not None:
            self._shadow_actor.SetVisibility(bool(on))

    def _rl_shadow_show(self):
        self._rl_sun_rest.stop()
        shade = view_shade.of(self)
        shade.set_shadow(self._rl_sun_map, self._sun_vec, self.shadow_settings()["strength"] / 100.0)
        self._rl_ground_shadow(False)

    def _rl_shadow_make(self):
        """The view rests: make the sun's picture and let the shadow fall on everything."""
        if not self._rl_shadow_wanted():
            return False
        if getattr(self, "_in_fast_drag", False) or self._drag is not None:
            self._rl_shadow_timer.start()
            return False
        can, _why = view_shade.works()
        meshes = self._rl_casters() if can else None
        if meshes is None:
            if not self._rl_sun_said:
                self._rl_sun_said = True
                self._rl_say("The shadow falls on the ground only: " + (
                    "the design is too big for the full shadow." if can else
                    "this computer's graphics cannot draw the full shadow."))
            return False
        if self._rl_sun_map is None:
            self._rl_sun_map = view_shade.SunMap()
        try:
            drawn = self._rl_sun_map.make(*view_shade.merge(meshes), self._sun_vec)
        except Exception:  # noqa: BLE001 - a driver that gives up: the ground shadow stays
            drawn = False
        if not drawn:
            self._rl_sun_key = None
            return False
        self._rl_sun_key = self._rl_shadow_state()
        self._rl_shadow_show()
        self.plotter.render()
        return True

    def _rl_casters(self):
        """The triangles that throw a shadow, or None when there are too many."""
        off = set(realism.get(self.project).get("no_cast", ()))
        off_b = {int(k.split(":")[1]) for k in off if k.startswith("building:")}
        off_m = {int(k.split(":")[1]) for k in off if k.startswith("model:")}
        out, count = [], 0
        for actor, o in zip(self.model_actors, self.model_objs):
            if not actor.GetVisibility() and not self.batch.shown:
                continue
            if getattr(o, "model_id", None) in off_m:
                continue
            if getattr(getattr(o, "pbr", None), "opacity", 1.0) < GLASS_BELOW:
                continue
            count += actor.GetMapper().GetInput().GetNumberOfCells()
            if count > view_shade.MAX_TRIANGLES:
                return None
            mesh = view_shade.actor_mesh(actor)
            if mesh is None:
                continue
            V, F = mesh
            ids = getattr(o, "building_ids", None)
            if off_b and ids is not None and len(ids) == len(F):
                F = F[[int(i) not in off_b for i in ids]]
            out.append((V, F))
        return out

    # ---- the box
    def open_shadow_box(self):
        box = QtWidgets.QDialog(self)
        box.setWindowTitle("Shadow on everything")
        lay = QtWidgets.QVBoxLayout(box)
        now = self.shadow_settings()
        was = dict(now)
        tick = QtWidgets.QCheckBox("The shadow falls on walls, roofs and models too")
        tick.setChecked(now["everywhere"])
        label = QtWidgets.QLabel(f"Darkness: {now['strength']} %")
        bar = QtWidgets.QSlider(Qt.Horizontal, minimum=0, maximum=100, value=now["strength"])
        bar.setMinimumWidth(280)
        note = QtWidgets.QLabel("Turn the sun on to see it (View › Sun). The Low graphics quality draws the shadow on "
                                "the ground only.")
        note.setWordWrap(True)
        note.setProperty("muted", True)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        buttons.accepted.connect(box.accept)
        buttons.rejected.connect(box.reject)
        for w in (tick, label, bar, note, buttons):
            lay.addWidget(w)

        def look(strength):
            label.setText(f"Darkness: {strength} %")
            shade = getattr(self, "_view_shade", None)
            if shade is not None and shade.sun_map is not None:  # only a look: it is kept with OK
                shade.set_shadow(shade.sun_map, None, strength / 100.0)
                self.plotter.render()

        bar.valueChanged.connect(look)
        if box.exec() == QtWidgets.QDialog.Accepted:
            self.set_shadow_look(tick.isChecked(), bar.value())
        else:
            look(was["strength"])
        box.deleteLater()

    def _rl_shadow_menu(self, menu):
        self._rl_shadow_act = QtGui.QAction("Shadow on everything", self, checkable=True, checked=True,
                                            toolTip="The sun's shadow falls on walls, roofs and models, not only on the "
                                                    "ground")
        self._rl_shadow_act.triggered.connect(lambda on: self.set_shadow_look(everywhere=on))
        menu.addAction(self._rl_shadow_act)
        for text, tip, fn in (
                ("Shadow darkness…", "How dark the sun's shadow is", self.open_shadow_box),
                ("Selection throws no shadow", "Glass, a tree or a sign that should not darken the rest",
                 lambda: self.set_casts_shadow(False)),
                ("Selection throws a shadow again", "The usual way", lambda: self.set_casts_shadow(True))):
            act = QtGui.QAction(text, self, toolTip=tip)
            act.triggered.connect(lambda _=False, f=fn: f())
            menu.addAction(act)

    def _rl_cmd_shadow(self, text):
        """SHADOWS · SHADOWS on · SHADOWS ground · SHADOWS 60"""
        word = str(text).strip().lower()
        if not word:
            return self.open_shadow_box()
        if word in ("on", "all", "everything"):
            new = self.set_shadow_look(everywhere=True)
        elif word in ("off", "ground"):
            new = self.set_shadow_look(everywhere=False)
        else:
            try:
                new = self.set_shadow_look(strength=float(word.rstrip("% ")))
            except ValueError:
                self._rl_say("Type ON, GROUND, or how dark from 0 to 100")
                return None
        self._rl_say(f"Sun shadow: on {'everything' if new['everywhere'] else 'the ground only'}, "
                     f"{new['strength']} % dark" + ("" if self.sun_on.isChecked() else ". Turn the sun on to see it"))
        return new
