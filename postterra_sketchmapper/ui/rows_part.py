"""Edit This Copy Row: copies along a path and arrays changed after they were made (copy_rows.py). A part of
PanelExtras."""
from __future__ import annotations

from PySide6 import QtWidgets

from .. import copy_rows as cr


class RowBox(QtWidgets.QDialog):
    """The settings of one row of copies; *new_path*: the button for another path was pressed."""

    def __init__(self, win, r):
        super().__init__(win)
        self.setWindowTitle("Edit this copy row")
        self.kind, self.new_path = r["kind"], False
        s = self.was = cr.settings_of(win.project, r)
        form = QtWidgets.QFormLayout(self)
        form.addRow(QtWidgets.QLabel(f"{cr.KINDS[r['kind']]}: {cr.count_of(win.project, r):,} now"))

        def whole(v, lo=1):
            return QtWidgets.QSpinBox(minimum=lo, maximum=cr.MOST, value=int(v))

        def metres(v, lo=-1e6):
            w = QtWidgets.QDoubleSpinBox(minimum=lo, maximum=1e6, decimals=3, suffix=" m")
            w.setValue(float(v))
            return w

        if self.kind == "path":
            self.by = QtWidgets.QComboBox()
            self.by.addItems(["Number of copies", "Distance between them"])
            self.count = whole(s.get("count") or max(cr.count_of(win.project, r), 1))
            self.spacing = metres(s.get("spacing") or 1.0, 0.001)
            self.turn = QtWidgets.QCheckBox("The copies turn with the path")
            self.turn.setChecked(s["turn"])
            form.addRow("Set the", self.by)
            form.addRow("Number", self.count)
            form.addRow("Distance", self.spacing)
            form.addRow("", self.turn)

            def switch(i):
                self.count.setEnabled(i == 0)
                self.spacing.setEnabled(i == 1)
            self.by.currentIndexChanged.connect(switch)
            self.by.setCurrentIndex(1 if "spacing" in s else 0)
            switch(self.by.currentIndex())
            path = QtWidgets.QPushButton("Draw another path…")
            path.setToolTip("Click the points of the new path, Enter, then type the number or the distance")

            def other():
                self.new_path = True
                self.accept()
            path.clicked.connect(lambda *_: other())
            form.addRow("Path", path)
        elif self.kind == "grid":
            self.rows, self.cols = whole(s["rows"]), whole(s["cols"])
            self.dy, self.dx = metres(s["dy"]), metres(s["dx"])
            for label, w in (("Rows (along Y)", self.rows), ("Distance between rows", self.dy),
                             ("Columns (along X)", self.cols), ("Distance between columns", self.dx)):
                form.addRow(label, w)
        else:
            self.count = whole(s["count"], 2)
            self.angle = QtWidgets.QDoubleSpinBox(minimum=-360, maximum=360, decimals=2, suffix="°")
            self.angle.setValue(s["angle"])
            self.centre = [metres(c) for c in s["centre"]]
            form.addRow("Number, the first one too", self.count)
            form.addRow("Angle to fill", self.angle)
            form.addRow("Centre X", self.centre[0])
            form.addRow("Centre Y", self.centre[1])
        note = QtWidgets.QLabel("The copies are made again from the first one. Changes to single copies are lost, unless "
                                "they are copies of a component.")
        note.setWordWrap(True)
        form.addRow(note)
        box = QtWidgets.QDialogButtonBox()
        ok = box.addButton("OK", QtWidgets.QDialogButtonBox.AcceptRole)
        box.addButton("Cancel", QtWidgets.QDialogButtonBox.RejectRole)
        ok.clicked.connect(self.accept)
        box.rejected.connect(self.reject)
        form.addRow(box)

    def settings(self) -> dict:
        if self.kind == "path":
            how = {"count": self.count.value()} if self.by.currentIndex() == 0 else {"spacing": self.spacing.value()}
            return {**how, "turn": self.turn.isChecked()}
        if self.kind == "grid":
            return {"rows": self.rows.value(), "cols": self.cols.value(), "dx": self.dx.value(), "dy": self.dy.value()}
        return {"count": self.count.value(), "angle": self.angle.value(), "centre": [w.value() for w in self.centre]}


class RowsPart:
    def _px_row_now(self) -> dict | None:
        bids, mids = self._selection()
        return cr.row_of(self.project, bids, mids) if bids or mids else None

    def edit_copy_row(self, *_args) -> bool:
        r = self._px_row_now()
        if r is None:
            self._hint("Select one of the copies of Copy Along Path or Array first")
            return False
        box = RowBox(self, r)
        if box.exec() != QtWidgets.QDialog.Accepted:
            return False
        if box.new_path:
            return self._px_row_draw_path(r)
        return self.change_copy_row(r["id"], **box.settings())

    def change_copy_row(self, rid, **settings) -> bool:
        try:
            new_b, new_m = cr.change(self.project, rid, **settings)
        except ValueError as e:
            self._hint(str(e))
            return False
        self._after_model_change(select=list(new_b))
        self._set_selection(set(new_b), set(new_m))
        r = next(x for x in self.project.panel_data["rows"] if x["id"] == rid)
        n = cr.count_of(self.project, r)
        self._hint(f"{n:,} cop{'y' if n == 1 else 'ies'} now · Ctrl+Z to undo")
        return True

    def _px_row_draw_path(self, r) -> bool:
        bids, mids = cr.items(self.project, r["from"])
        if not bids and not mids:
            bids, mids = cr.items(self.project, r["made"])
        self._set_selection(set(bids), set(mids))
        self.set_mode("copypath")
        self._ext_state = {"mode": "copypath", "pts": [], "bids": set(bids), "mids": set(mids), "turn": r["turn"],
                           "row": r["id"]}
        self._hint("Click the points of the new path · Enter ends it, the first point closes it · Esc leaves it as it is")
        return True

    def _px_row_path_given(self, rid, how) -> bool:
        """The other path was drawn and the number or distance typed (ui/extension_tools.py)."""
        self._ext_preview()
        ok = self.change_copy_row(rid, **how)
        self._ext_state = None
        self.set_mode("select")
        return ok or True

    def _px_row_typed(self, text="") -> bool:
        """EDITCOPIES, or with the number (12) or the distance (2.5m) of copies along a path."""
        t = str(text).strip()
        if not t:
            return self.edit_copy_row()
        r = self._px_row_now()
        if r is None:
            return self.edit_copy_row()
        if r["kind"] == "grid":
            self._hint("Leave it empty for an array in rows: EDITCOPIES opens its box")
            return False
        if t.isdigit():
            return self.change_copy_row(r["id"], count=int(t))
        from .. import cad

        try:
            step = cad.parse_length(t)
        except Exception:  # noqa: BLE001 - whatever was typed
            step = None
        if step is None or r["kind"] != "path":
            self._hint("Type how many copies (12)" + (" or the distance (2.5m)" if r["kind"] == "path" else ""))
            return False
        return self.change_copy_row(r["id"], spacing=step)

    def _ext_context_items(self, menu):
        super()._ext_context_items(menu)
        if self._px_row_now() is not None:
            menu.addAction("Edit this copy row…", self.edit_copy_row)

    def _px_row_entity(self, form):
        """Entity Info of a copy in a row: what the row is and the button."""
        r = self._px_row_now()
        if r is None:
            return
        b = QtWidgets.QPushButton(f"{cr.count_of(self.project, r):,} copies · Edit…")
        b.setObjectName("EntityRow")
        b.setToolTip("Change the number, the distance or the path of these copies")
        b.clicked.connect(lambda *_: self.edit_copy_row())
        form.addRow("Copy row", b)
