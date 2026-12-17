"""The two windows of components with options: filling in a copy's options, and setting up which options there are and
what they do (component_options.py does the work)."""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from .. import component_options as co
from .. import materials as mats

Qt = QtCore.Qt

HELP = ("Formulas know + - * / ^ and brackets, if(question, yes, no), = <> < > <= >=, and, or, not, min, max, round, "
        "nearest(value, step), floor, ceil, abs, sqrt, mod, and sin, cos, tan in degrees. Lengths are metres; write "
        "900 mm or 6 ft if you like. Use an option by its name (width). In a part's own row, size_x, size_y, size_z "
        "and x, y, z are the part as it was drawn, copy is the number of the copy (0, 1, 2 …) and copies how many "
        "there are. Another part is post.size_x, post.x …; everything together is whole.size_x. An empty box leaves "
        "that as it was drawn.")


def _note(text: str = "") -> QtWidgets.QLabel:
    lab = QtWidgets.QLabel(text)
    lab.setWordWrap(True)
    lab.setProperty("muted", True)
    return lab


class OptionValuesBox(QtWidgets.QDialog):
    """Fill in the options of a component copy. ``apply(values)`` is called by Apply and OK; it raises ValueError."""

    def __init__(self, parent, prj, original, values: dict, count: int, apply):
        super().__init__(parent)
        self.setWindowTitle(f"Options of {original.name}")
        self.setMinimumWidth(380)
        self.prj, self.original, self.apply = prj, original, apply
        self.spec = co.spec_of(original)
        self.fields: dict = {}
        form = QtWidgets.QFormLayout()
        for o in self.spec["options"]:
            if o["ask"]:
                w = self.fields[o["name"]] = self._field(o, values.get(o["name"], o["value"]))
                form.addRow(o["label"], w)
        if not self.fields:
            form.addRow(_note("This component has rules but no options to fill in."))
        self.said = _note()
        btns = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Apply
                                          | QtWidgets.QDialogButtonBox.Cancel
                                          | QtWidgets.QDialogButtonBox.RestoreDefaults)
        self.ok, self.use = btns.button(btns.StandardButton.Ok), btns.button(btns.StandardButton.Apply)
        btns.button(btns.StandardButton.RestoreDefaults).setText("As designed")
        btns.button(btns.StandardButton.RestoreDefaults).clicked.connect(self.reset)
        btns.accepted.connect(self._accept)
        btns.rejected.connect(self.reject)
        self.use.clicked.connect(lambda: self._use())
        lay = QtWidgets.QVBoxLayout(self)
        if count > 1:
            lay.addWidget(_note(f"For the {count} selected copies."))
        lay.addLayout(form)
        lay.addWidget(self.said)
        lay.addWidget(btns)
        self.check()

    def _field(self, o: dict, value):
        kind = o["kind"]
        if kind == "yesno":
            w = QtWidgets.QCheckBox()
            w.toggled.connect(self.check)
        elif kind in ("choice", "material"):
            w = QtWidgets.QComboBox()
            w.setEditable(kind == "material")
            w.addItems(o["choices"] if kind == "choice" else
                       ["", *(o["choices"] or [m.name for m in mats.materials_in(self.prj)])])
            if kind == "material":
                w.lineEdit().setPlaceholderText("As drawn; or a material, RAL 7016, #A1B2C3")
            w.currentTextChanged.connect(self.check)
        else:
            w = QtWidgets.QLineEdit()
            w.setPlaceholderText({"length": "1.2 m, 900 mm", "number": "a number"}.get(kind, ""))
            w.textChanged.connect(self.check)
        self._fill(w, o, value)
        return w

    @staticmethod
    def _fill(w, o, value):
        text = f"{value:g}" if isinstance(value, (int, float)) else str(value)
        if isinstance(w, QtWidgets.QCheckBox):
            try:
                w.setChecked(bool(co.Formula(text).value()) if text.strip() else False)
            except ValueError:
                w.setChecked(False)
        elif isinstance(w, QtWidgets.QComboBox):
            at = w.findText(text)
            if at < 0 and not w.isEditable() and text:
                w.addItem(text)
                at = w.count() - 1
            w.setCurrentIndex(at) if at >= 0 else w.setEditText(text)
        else:
            w.setText(text + (" m" if o["kind"] == "length" and isinstance(value, (int, float)) else ""))

    def reset(self):
        for o in self.spec["options"]:
            if o["name"] in self.fields:
                self._fill(self.fields[o["name"]], o, o["value"])

    def values(self) -> dict:
        """What is filled in, without what is as the options say anyway."""
        out = {}
        for o in self.spec["options"]:
            w = self.fields.get(o["name"])
            if w is None:
                continue
            if isinstance(w, QtWidgets.QCheckBox):
                v = float(w.isChecked())
                try:
                    same = float(bool(co.Formula(str(o["value"])).value())) if str(o["value"]).strip() else 0.0
                except ValueError:
                    same = None
            elif isinstance(w, QtWidgets.QComboBox):
                v, same = w.currentText().strip(), str(o["value"]).strip()
            else:
                v = w.text().strip()
                same = f"{o['value']:g}{' m' if o['kind'] == 'length' else ''}" if isinstance(o["value"], (int, float)) \
                    else str(o["value"]).strip()
            if v != same and v != "":
                out[o["name"]] = v
        return out

    def check(self, *_):
        """Say what the values give, or what is wrong with them."""
        if not hasattr(self, "use"):
            return
        good = True
        try:
            rows = co.results(self.prj, self.original, self.spec, self.values())
            for _p, _m, mat, _h in rows:
                if mat:
                    co._look(self.prj, mat)
            n = sum(len(m) for _p, m, _l, _h in rows)
            good = n > 0
            self.said.setText(f"{n:,} part{'' if n == 1 else 's'}" if n else "Nothing is left to see with these values.")
        except ValueError as e:
            good = False
            self.said.setText(str(e))
        self.ok.setEnabled(good)
        self.use.setEnabled(good)

    def _use(self) -> bool:
        try:
            self.apply(self.values())
        except ValueError as e:
            self.said.setText(str(e))
            return False
        return True

    def _accept(self):
        if self._use():
            self.accept()


class OptionSetupBox(QtWidgets.QDialog):
    """Set up a component's options (top) and what they do to its parts (bottom)."""

    COLUMNS = ("Name", "Shown as", "Kind", "Value or formula", "Choices (a; b; c)", "Ask")

    def __init__(self, parent, prj, original):
        super().__init__(parent)
        self.setWindowTitle(f"Set up the options of {original.name}")
        self.resize(980, 620)
        self.prj, self.original = prj, original
        self.parts = co.parts_of(prj, original)
        spec = co.spec_of(original) or {"options": [], "parts": {}}
        self.options = QtWidgets.QTableWidget(0, len(self.COLUMNS))
        self.options.setHorizontalHeaderLabels(self.COLUMNS)
        self.options.horizontalHeader().setStretchLastSection(False)
        for k, w in enumerate((110, 170, 110, 260, 200, 50)):
            self.options.setColumnWidth(k, w)
        self.rules = QtWidgets.QTableWidget(len(self.parts), len(co.RULES))
        self.rules.setHorizontalHeaderLabels(list(co.RULES.values()))
        self.rules.setVerticalHeaderLabels([p.name + (f"  ({p.word})" if p.key != co.ALL else "  (whole)")
                                            for p in self.parts])
        for r, p in enumerate(self.parts):
            for c, what in enumerate(co.RULES):
                it = QtWidgets.QTableWidgetItem(spec["parts"].get(p.key, {}).get(what, ""))
                if p.key == co.ALL and not what.startswith("size_"):
                    it.setFlags(Qt.NoItemFlags)
                k = "xyz".find(what[-1]) if what[-2:-1] in ("", "_") else -1
                if k >= 0 and not what.startswith("gap_"):
                    drawn = (p.size if what.startswith("size_") else p.lo)[k]
                    it.setToolTip(f"As drawn: {drawn:.3f} m")
                self.rules.setItem(r, c, it)
        for o in spec["options"]:
            self.add(o)
        add, gone = QtWidgets.QPushButton("Add option"), QtWidgets.QPushButton("Remove option")
        add.clicked.connect(lambda: self.add())
        gone.clicked.connect(self.remove)
        self.said = _note()
        btns = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        self.ok = btns.button(btns.StandardButton.Ok)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(add)
        row.addWidget(gone)
        row.addStretch(1)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(QtWidgets.QLabel("Options: what can be filled in on each copy"))
        lay.addWidget(self.options, 2)
        lay.addLayout(row)
        lay.addWidget(QtWidgets.QLabel("Rules: what the parts do with them"))
        lay.addWidget(self.rules, 3)
        lay.addWidget(_note(HELP))
        lay.addWidget(self.said)
        lay.addWidget(btns)
        self.options.itemChanged.connect(self.check)
        self.rules.itemChanged.connect(self.check)
        self.check()

    def add(self, o: dict | None = None):
        if o is None:
            names = {x["name"] for x in self.spec()["options"]}
            name = next(n for n in ("width", "height", "length", "count", *(f"option_{i}" for i in range(1, 99)))
                        if n not in names)
            size = self.parts[0].size if self.parts else (1, 1, 1)
            value = {"width": size[0], "length": size[1], "height": size[2]}.get(name, 1)
            o = {"name": name, "label": name.replace("_", " ").capitalize(),
                 "kind": "length" if name in ("width", "height", "length") else "number", "value": f"{value:.4g}",
                 "choices": [], "ask": True}
        r = self.options.rowCount()
        self.options.blockSignals(True)
        self.options.insertRow(r)
        value = f"{o['value']:g}" if isinstance(o["value"], (int, float)) else str(o["value"])
        for c, text in ((0, o["name"]), (1, o["label"]), (3, value), (4, "; ".join(o["choices"]))):
            self.options.setItem(r, c, QtWidgets.QTableWidgetItem(text))
        kind = QtWidgets.QComboBox()
        for k, label in co.KINDS.items():
            kind.addItem(label, k)
        kind.setCurrentIndex(list(co.KINDS).index(o["kind"]))
        kind.currentIndexChanged.connect(self.check)
        self.options.setCellWidget(r, 2, kind)
        ask = QtWidgets.QTableWidgetItem()
        ask.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
        ask.setCheckState(Qt.Checked if o["ask"] else Qt.Unchecked)
        ask.setToolTip("Off: it is only worked out, not asked")
        self.options.setItem(r, 5, ask)
        self.options.blockSignals(False)
        if hasattr(self, "ok"):
            self.check()

    def remove(self):
        rows = sorted({i.row() for i in self.options.selectedIndexes()} or
                      ({self.options.currentRow()} if self.options.currentRow() >= 0 else set()), reverse=True)
        for r in rows:
            self.options.removeRow(r)
        self.check()

    def spec(self) -> dict:
        def text(table, r, c):
            it = table.item(r, c)
            return it.text().strip() if it is not None else ""

        t = self.options
        options = [{"name": text(t, r, 0), "label": text(t, r, 1), "kind": t.cellWidget(r, 2).currentData(),
                    "value": text(t, r, 3), "choices": text(t, r, 4).split(";"),
                    "ask": t.item(r, 5).checkState() == Qt.Checked} for r in range(t.rowCount())]
        parts = {}
        for r, p in enumerate(self.parts):
            rules = {what: text(self.rules, r, c) for c, what in enumerate(co.RULES) if text(self.rules, r, c)}
            if rules:
                parts[p.key] = rules
        return {"options": options, "parts": parts}

    def check(self, *_):
        try:
            spec = co.checked(self.spec())
            values = co.option_values(self.prj, self.original, spec)
            rows = co.results(self.prj, self.original, spec)
            for _p, _m, mat, _h in rows:
                if mat:
                    co._look(self.prj, mat)
            shown = [f"{k} = {v:.4g}" if isinstance(v, float) else f"{k} = {v}" for k, v in values.items()]
            self.said.setText(("Now: " + ", ".join(shown) + ". " if shown else "")
                              + f"{sum(len(m) for _p, m, _l, _h in rows):,} parts")
            self.ok.setEnabled(any(m for _p, m, _l, _h in rows))
        except ValueError as e:
            self.said.setText(str(e))
            self.ok.setEnabled(False)


