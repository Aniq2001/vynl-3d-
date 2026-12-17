"""See-through surfaces, for the main window: Edit > See-through and glass… and the typed SEETHROUGH (see_through.py).
A part of MoreRealism (ui/more_realism.py)."""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt

from .. import see_through as st
from ..pbr_materials import apply_pbr_to_vtk_property, reset_vtk_property_default

FACE_MODE = "seeface"
WHERE = (("walls", "Walls"), ("roof", "Roof"), ("all", "Whole building"))


class SeeThroughPart:
    _rl_glass = None  # what the next click on a face gives it: ("opacity", per cent) or ("glass", name)

    # ---- doing it
    def see_through(self, value, keys=None, surface: str = "walls") -> bool:
        """Make the selection (or *keys*) *value* per cent solid, or one of the ready glasses by its name."""
        try:
            if keys is None:
                keys = st.keys_for(self.project, *self._selection(), surface=surface)
            try:
                said = f"{st.set_opacity(self.project, keys, value)} % solid"
            except st.SeeThroughError:
                if any(c.isdigit() for c in str(value)):
                    raise
                said = st.set_glass(self.project, keys, value)
        except st.SeeThroughError as e:
            self._rl_say(str(e))
            return False
        self._after_model_change(select=self._selection()[0])
        self._sync_pbr_panel()
        self._rl_say(f"See-through: {said} · Ctrl+Z to undo")
        return True

    def _rl_cmd_see_through(self, text):
        """SEETHROUGH 40 · SEETHROUGH roof 40 · SEETHROUGH green glass · SEETHROUGH face 40 · SEETHROUGH (the box)"""
        words = str(text).split()
        if not words:
            return self.open_see_through()
        where = words[0].lower()
        if where == "face":
            return self.see_through_face(" ".join(words[1:]) or "50")
        surface = {"walls": "walls", "wall": "walls", "roof": "roof", "all": "all"}.get(where)
        rest = " ".join(words[1:] if surface else words)
        return self.see_through(rest or "50", surface=surface or "walls")

    def see_through_face(self, value) -> bool:
        """The next click on a face of a building makes that face see-through."""
        try:
            self._rl_glass = st.percent(value)
        except st.SeeThroughError as e:
            try:
                if any(c.isdigit() for c in str(value)):
                    raise
                self._rl_glass = st.find_glass(value)
            except st.SeeThroughError as other:
                self._rl_say(str(e if other is e else other))
                return False
        self.set_mode(FACE_MODE)
        self._rl_say("Click the faces to make see-through; Esc when done")
        return True

    def _rl_face_click(self, x, y) -> bool:
        return self.rl_face_at(self._model_hit(x, y))

    def rl_face_at(self, hit) -> bool:
        """One face under a click (a model is taken whole: its parts have no faces of their own here)."""
        if hit is None or (hit.get("bid") is None and hit.get("mid") is None):
            self._rl_say("Click a face of a building, or a model")
            return False
        if hit.get("bid") is None:
            return self.see_through(self._rl_glass, keys=st.keys_for(self.project, models=[hit["mid"]]))
        bid = int(hit["bid"])
        fk = hit.get("face_key") or self.project.face_key_at(bid, hit["pos"], hit["normal"],
                                                             roof_part=bool(hit.get("roof")))
        if not fk:
            self._rl_say("That face cannot be found; click nearer its middle")
            return False
        return self.see_through(self._rl_glass, keys=st.face_keys(self.project, bid, str(fk)))

    # ---- drawing: a finish that only says how see-through a surface is keeps the plain look
    def _rl_plain_looks(self):
        if self.face_style not in ("textured", "shaded"):
            return
        lit = bool(self.main_view.renderer.GetUseImageBasedLighting())
        for actor, o in zip(self.model_actors, self.model_objs):
            glass = st.is_glass(getattr(o, "pbr", None))
            if glass and lit:
                apply_pbr_to_vtk_property(actor.GetProperty(), o.pbr)
            elif glass or st.only_opacity(getattr(o, "pbr", None)):
                prop = actor.GetProperty()
                reset_vtk_property_default(prop)
                prop.SetOpacity(float(o.pbr.opacity))
                if glass:  # with no sky to mirror, the shiny finish would only be dark
                    prop.SetSpecular(0.5)
                    prop.SetSpecularPower(70)

    # ---- the box
    def open_see_through(self):
        old = getattr(self, "_rl_see_box", None)
        if old is not None:
            old.close()
            old.deleteLater()
        self._rl_see_box = SeeThroughBox(self)
        self._rl_see_box.show()
        return self._rl_see_box


class SeeThroughBox(QtWidgets.QDialog):
    """How solid the selection is: a slider, the ready glasses, and a button to click single faces."""

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.setWindowTitle("See-through and glass")
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        lay = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QFormLayout()
        self.target = QtWidgets.QLabel()
        self.target.setWordWrap(True)
        form.addRow("For", self.target)
        self.where = QtWidgets.QComboBox()
        for key, label in WHERE:
            self.where.addItem(label, key)
        form.addRow("Surface", self.where)
        self.bar = QtWidgets.QSlider(Qt.Horizontal, minimum=st.LEAST, maximum=100, value=50)
        self.bar.setMinimumWidth(240)
        self.number = QtWidgets.QSpinBox(minimum=st.LEAST, maximum=100, value=50, suffix=" %")
        self.bar.valueChanged.connect(self.number.setValue)
        self.number.valueChanged.connect(self.bar.setValue)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.bar, 1)
        row.addWidget(self.number)
        form.addRow("Solid", row)
        self.glass = QtWidgets.QComboBox()
        self.glass.addItem("Keep the paint", None)
        for name in st.GLASS:
            self.glass.addItem(name, name)
        self.glass.currentIndexChanged.connect(self._glass_picked)
        form.addRow("Glass", self.glass)
        lay.addLayout(form)
        note = QtWidgets.QLabel("100 % is solid. See-through things need a little more drawing time; at the Low graphics "
                                "quality they are drawn more simply.")
        note.setWordWrap(True)
        note.setProperty("muted", True)
        lay.addWidget(note)
        buttons = QtWidgets.QDialogButtonBox()
        self.use = buttons.addButton("Use", QtWidgets.QDialogButtonBox.AcceptRole)
        self.face = buttons.addButton("Click faces…", QtWidgets.QDialogButtonBox.ActionRole)
        self.solid = buttons.addButton("Make solid", QtWidgets.QDialogButtonBox.ActionRole)
        buttons.addButton(QtWidgets.QDialogButtonBox.Close)
        self.use.clicked.connect(self.apply)
        self.face.clicked.connect(lambda: self.win.see_through_face(self.value()))
        self.solid.clicked.connect(lambda: self.win.see_through(100, surface=self.where.currentData()))
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)
        self.where.currentIndexChanged.connect(self.follow)
        self._timer = QtCore.QTimer(self, interval=400, timeout=self._same)  # the selection can change while it is open
        self._timer.start()
        self._seen = None
        self.follow()

    def _glass_picked(self):
        name = self.glass.currentData()
        if name:
            self.bar.setValue(st.GLASS[name][1])
        self.bar.setEnabled(name is None)
        self.number.setEnabled(name is None)

    def value(self):
        return self.glass.currentData() or self.bar.value()

    def _same(self):
        if self._seen != self.win._selection():
            self.follow()

    def follow(self):
        bids, mids = self._seen = self.win._selection()
        said = [f"{len(bids)} building{'s' if len(bids) != 1 else ''}"] if bids else []
        said += [f"{len(mids)} model{'s' if len(mids) != 1 else ''}"] if mids else []
        self.target.setText(" and ".join(said) + " selected" if said else "All buildings (nothing is selected)")
        self.where.setEnabled(bool(bids) or not mids)
        try:
            keys = st.keys_for(self.win.project, bids, mids, self.where.currentData())
        except st.SeeThroughError:
            return
        if self.glass.currentData() is None:
            self.bar.setValue(st.opacity_of(self.win.project, keys[0]))

    def apply(self):
        self.win.see_through(self.value(), surface=self.where.currentData())
