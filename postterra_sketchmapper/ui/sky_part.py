"""The sky picture for the main window (sky_picture.py): View > Lifelike view > Sky picture… and the typed SKY. A part of
MoreRealism (ui/more_realism.py)."""
from __future__ import annotations

from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import realism, sky_picture as sp, view_shade
from . import graphics

PICTURES = "Sky pictures (*.hdr *.jpg *.jpeg *.png *.tif *.tiff *.webp)"


class SkyPart:
    _rl_sky = None
    _rl_sky_tags = ()
    _rl_sky_told = None  # the picture that could not be used: said once
    _rl_sky_lit = False

    def sky(self) -> dict | None:
        return realism.get(self.project).get("sky")

    def set_sky(self, picture=None, turn=None, show=None, light=None) -> bool:
        """A sky picture (a file, or "ready:Clear day"), or None for the usual background; one undo step."""
        now = self.sky() or {}
        if picture is None and turn is None and show is None and light is None:
            new = None
        else:
            new = sp.clean_sky({"picture": picture or now.get("picture"),
                                "turn": now.get("turn", 0.0) if turn is None else turn,
                                "show": now.get("show", True) if show is None else show,
                                "light": now.get("light", True) if light is None else light})
            if new is None and (picture or not now):
                self._rl_say("Pick a sky first: View › Lifelike view › Sky picture")
                return False
            if new is not None:
                try:
                    self._rl_sky_load(new)
                except sp.SkyError as e:
                    self._rl_say(str(e))
                    return False
        realism.put(self.project, sky=new)
        self._rl_sky_sync()
        self.plotter.render()
        return True

    def _rl_sky_load(self, sky):
        if self._rl_sky is None:
            self._rl_sky = sp.Sky()
            view_shade.of(self).skip.add(self._rl_sky.actor.__this__)
        QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self._rl_sky.set(sky["picture"], sky["turn"])
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()

    def _rl_sky_sync(self):
        """Make the views show the project's sky (after a change, an undo, another project or graphics quality)."""
        sky = self.sky()
        if sky is None and self._rl_sky is None:
            return
        if sky is not None:
            try:
                self._rl_sky_load(sky)
                self._rl_sky_told = None
            except sp.SkyError as e:
                if self._rl_sky_told != sky["picture"]:
                    self._rl_sky_told = sky["picture"]
                    self._rl_say(str(e))
                sky = None
                if self._rl_sky is None:
                    return
        views = [v.renderer for v in self.order if not self._is_plan(v)]
        for ren, tag in self._rl_sky_tags:
            ren.RemoveObserver(tag)
        self._rl_sky_tags = ()
        main = self.main_view.renderer
        if sky is not None and sky["show"]:
            if not main.HasViewProp(self._rl_sky.actor):
                main.AddViewProp(self._rl_sky.actor)  # the other 3D views take it from there
            self._rl_sky_tags = [(r, r.AddObserver("StartEvent", self._rl_sky_place)) for r in views]
        elif main.HasViewProp(self._rl_sky.actor):
            main.RemoveViewProp(self._rl_sky.actor)
        lit = sky is not None and sky["light"] and graphics.current().level != "low"
        for r in views:
            self._rl_sky.light_up(r, lit)
        if lit != self._rl_sky_lit:
            self._rl_sky_lit = lit
            self._rl_plain_looks()

    def _rl_sky_place(self, renderer, *_):
        self._rl_sky.place(renderer)

    def _rl_sky_quality(self, usual, *args, **kwargs):
        out = usual(*args, **kwargs)
        self._rl_sky_sync()
        return out

    # ---- the box, the menu, the command
    def open_sky_box(self):
        was = self.sky()
        box = SkyBox(self)
        ok = box.exec() == QtWidgets.QDialog.Accepted
        look = box.look()
        if ok:
            self.set_sky(**look) if look else self.set_sky(None)
        elif was is not None and self._rl_sky is not None:
            self._rl_sky_sync()
            self.plotter.render()
        box.deleteLater()

    def _rl_sky_menu(self, menu):
        act = QtGui.QAction("Sky picture…", self, toolTip="A sky all round the design, also as the light for glass and "
                                                          "metal")
        act.triggered.connect(lambda *_: self.open_sky_box())
        menu.addAction(act)

    def _rl_cmd_sky(self, text):
        """SKY · SKY clear day · SKY C:\\skies\\park.hdr · SKY turn 90 · SKY light off · SKY off"""
        text = str(text).strip().strip('"')
        low = text.lower()
        if not low:
            return self.open_sky_box()
        if low in ("off", "none"):
            return self.set_sky(None)
        words = low.split()
        if words[0] in ("turn", "light", "show") and len(words) == 2:
            if self.sky() is None:
                self._rl_say("Pick a sky first, for example SKY clear day")
                return None
            if words[0] != "turn":
                return self.set_sky(**{words[0]: words[1] not in ("off", "no", "0")})
            try:
                return self.set_sky(turn=float(words[1]))
            except ValueError:
                self._rl_say("Type the turn in degrees, for example SKY turn 90")
                return None
        ready = next((n for n in sp.READY if low == n.lower() or low in n.lower().split()), None)
        return self.set_sky("ready:" + ready if ready else text)


class SkyBox(QtWidgets.QDialog):
    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.setWindowTitle("Sky picture")
        now = win.sky()
        form = QtWidgets.QFormLayout(self)
        self.pick = QtWidgets.QComboBox()
        self.pick.addItem("The usual background", None)
        for name in sp.READY:
            self.pick.addItem(name, "ready:" + name)
        if now and self.pick.findData(now["picture"]) < 0:
            self.pick.addItem(Path(now["picture"]).name, now["picture"])
        self.pick.setCurrentIndex(max(0, self.pick.findData(now["picture"] if now else None)))
        own = QtWidgets.QPushButton("Own picture…")
        own.setAutoDefault(False)
        own.clicked.connect(self._own)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.pick, 1)
        row.addWidget(own)
        form.addRow("Sky", row)
        self.turn = QtWidgets.QSlider(Qt.Horizontal, minimum=0, maximum=359, value=round(now["turn"]) % 360 if now else 0)
        self.turn.setMinimumWidth(260)
        self.told = QtWidgets.QLabel(f"{self.turn.value()}°")
        turn = QtWidgets.QHBoxLayout()
        turn.addWidget(self.turn, 1)
        turn.addWidget(self.told)
        form.addRow("Turned by", turn)
        self.show_box = QtWidgets.QCheckBox("Show it behind the design")
        self.show_box.setChecked(now["show"] if now else True)
        self.light_box = QtWidgets.QCheckBox("Glass and metal mirror it (not at the Low graphics quality)")
        self.light_box.setChecked(now["light"] if now else True)
        form.addRow(self.show_box)
        form.addRow(self.light_box)
        note = QtWidgets.QLabel("An own picture shows all directions and is twice as wide as high (.hdr, .jpg, .png). It "
                                "stays in its place on this computer; the project only remembers where it is.")
        note.setWordWrap(True)
        note.setProperty("muted", True)
        form.addRow(note)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        self.wait = QtCore.QTimer(self, singleShot=True, interval=40, timeout=self._try)
        self.turn.valueChanged.connect(lambda v: (self.told.setText(f"{v}°"), self.wait.start()))

    def _own(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Sky picture", "", PICTURES)
        if path:
            if self.pick.findData(path) < 0:
                self.pick.addItem(Path(path).name, path)
            self.pick.setCurrentIndex(self.pick.findData(path))

    def _try(self):
        """The sky that is shown turns along with the slider."""
        sky = self.win._rl_sky
        if sky is not None and self.win.sky() is not None:
            sky.turn = float(self.turn.value())
            self.win.plotter.render()

    def look(self) -> dict | None:
        if self.pick.currentData() is None:
            return None
        return {"picture": self.pick.currentData(), "turn": float(self.turn.value()),
                "show": self.show_box.isChecked(), "light": self.light_box.isChecked()}
