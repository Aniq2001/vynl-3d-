"""The quantities of the design in a small window that keeps itself up to date, the element type (IFC) new buildings get,
and tidying up: everything unused at once, one material in place of another. A part of PanelExtras."""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from .. import entity_facts as ef, materials, model_report as mr, panel_data, quick_ops
from .measure_make_dialogs import _button, _fill, _row, _table, _Window

LOOK_EVERY = 600  # ms between two looks at whether the design changed
SHOWN = (0, 1, 2, 3, 5, 6)  # the columns of the report that fit a small window


class LiveQuantities(_Window):
    """Generate Report's numbers, small, beside the view; they follow the design while the window is open."""

    def __init__(self, win):
        super().__init__(win, "Live quantities")
        self.resize(560, 340)
        self.by = QtWidgets.QComboBox()
        for key, label in mr.GROUPINGS:
            self.by.addItem(label, key)
        self.by.setCurrentIndex(max(0, self.by.findData("kind")))
        self.scope = QtWidgets.QComboBox()
        self.scope.addItem("Everything shown", "all")
        self.scope.addItem("The selection", "selection")
        self.table = _table()
        self.rows, self.seen, self.job, self.times = [], None, None, 0
        box = QtWidgets.QVBoxLayout(self)
        box.addLayout(_row("Group by", self.by, "List", self.scope, None))
        box.addWidget(self.table, 1)
        box.addWidget(self.said)
        box.addLayout(_row(None, _button("Copy", self.copy, "Copy the table, to paste in a spreadsheet"),
                           _button("Full report…", win.mm_report, "Prices, sizes and saving as a file"),
                           _button("Close", self.close)))
        for c in (self.by, self.scope):
            c.currentIndexChanged.connect(lambda *_: self.look())
        self.timer = QtCore.QTimer(self, interval=LOOK_EVERY)
        self.timer.timeout.connect(self.look)
        self.timer.start()
        self.look()

    def _mark(self) -> tuple:
        """Another one whenever the numbers could be others."""
        prj = self.prj
        chosen = self.scope.currentData() == "selection"
        picked = tuple(tuple(sorted(s)) for s in (self.win._selection() if chosen else mr.shown_items(prj)))
        return (id(prj), prj._rev, self.by.currentData(), picked, self.unit, len(prj.definitions),
                hash(tuple(id(b) for b in prj.buildings)),
                hash(tuple((m.id, m.matrix.tobytes(), m.name, m.layer, *map(id, m.parts)) for m in prj.models)))

    def look(self):
        """The design as it is now, when it changed since the last look."""
        if self.job is not None or self.win.project is None:
            return
        mark = self._mark()
        if mark == self.seen:
            return
        self.seen = mark
        prj, by, (bids, mids) = self.prj, self.by.currentData(), mark[3]
        if self.win.synchronous or ef.weight(prj, bids, mids) <= 10 * ef.QUICK:
            return self._show(mr.build_report(prj, by, bids, mids))
        from ..gui import _Task

        as_now = prj.snapshot()
        self.say("Counting…")
        task = self.job = _Task(lambda: mr.build_report(as_now, by, bids, mids))

        def done(rows):
            self.job = None
            self._show(rows)
            self.look()  # it may have changed while this was counted

        def failed(_why):
            self.job = None
            self.say("This could not be counted.")
        task.signals.done.connect(done)
        task.signals.failed.connect(failed)
        QtCore.QThreadPool.globalInstance().start(task)

    def _show(self, rows):
        self.rows, self.times = rows, self.times + 1
        head, body, total = mr.report_table(rows, "count", self.unit)
        self.cells = [[line[c] for c in SHOWN] for line in (head, *body, total)]
        _fill(self.table, self.cells[0], self.cells[1:], total=True)
        self.say("" if rows else "Nothing is selected." if self.scope.currentData() == "selection"
                 else "There is nothing in the model yet.")

    def copy(self):
        QtWidgets.QApplication.clipboard().setText(mr.table_text(self.cells))
        self.say("Copied: paste it in a spreadsheet")

    def closeEvent(self, e):
        self.timer.stop()
        super().closeEvent(e)

    def showEvent(self, e):
        self.timer.start()
        super().showEvent(e)


class QuantitiesPart:
    def live_quantities(self, *_args):
        return self._mm_open("live", lambda: LiveQuantities(self))

    # ---- the element type (IFC) of what is drawn next
    def new_ifc_type_dialog(self, *_args):
        from ..ifc_export import TYPES

        now = panel_data.get(self.project, "ifc_new", None)
        keys = [None, *TYPES]
        names = ["Automatic (by name and shape)", *TYPES.values()]
        text, ok = QtWidgets.QInputDialog.getItem(
            self, "Type of new buildings (IFC)", "What the buildings you draw from now on are in an IFC file:", names,
            keys.index(now) if now in keys else 0, False)
        return self.set_new_ifc_type(keys[names.index(text)]) if ok and text in names else False

    def set_new_ifc_type(self, ifc_type) -> bool:
        from ..ifc_export import TYPES

        changed = panel_data.put(self.project, ifc_new=ifc_type)
        what = TYPES[ifc_type] if ifc_type else "automatic"
        self._hint(f"New buildings are now: {what}" + (" (Ctrl+Z to undo)" if changed else ""))
        return True

    def _px_ifc_new_typed(self, text="") -> bool:
        from ..ifc_export import TYPES

        word = " ".join(str(text).lower().split())
        if not word:
            return self.new_ifc_type_dialog()
        if word in ("auto", "automatic"):
            return self.set_new_ifc_type(None)
        for cls, label in TYPES.items():
            if word in (cls.lower(), cls[3:].lower(), label.lower(), label.lower().split()[0]):
                return self.set_new_ifc_type(cls)
        self._hint(f"There is no type '{word}'. Use wall, slab, roof, column, beam, door, window, stair … or auto")
        return False

    # ---- tidying up
    def purge_everything(self, *_args) -> dict:
        """Components with no copy, then the tags and the materials (with their pictures) nothing uses: one undo step."""
        gone = purge_all(self.project)
        parts = [f"{len(v)} {k if len(v) != 1 else k[:-1]}" for k, v in gone.items() if v]
        if parts:
            self._after_model_change()
            if getattr(self, "_mt_window", None) is not None:
                self._mt_window.refresh()
        self._hint(f"Purged {', '.join(parts)} (Ctrl+Z to undo)" if parts else "Nothing unused to purge")
        return gone

    def _px_replace_material_typed(self, text="") -> bool:
        """REPLACEMATERIAL old > new, or empty for the window with the list."""
        halves = [h.strip() for h in str(text).split(">")]
        if len(halves) != 2 or not all(halves):
            if str(text).strip():
                self._hint("Type the two names with > between them: REPLACEMATERIAL Brick > White paint")
                return False
            self.run_command("MATERIALS")
            self._hint("Pick a material in the list, then Replace with…")
            return True
        found = [materials.find(self.project, h) for h in halves]
        for m, name in zip(found, halves):
            if m is None:
                self._hint(f"There is no one material called '{name}' in the design")
                return False
        n = materials.put_in_place(self.project, found[0].key, found[1].key)
        if found[0].key != found[1].key:
            self._after_model_change()
            if getattr(self, "_mt_window", None) is not None:
                self._mt_window.refresh()
        self._hint(f"{found[1].name} in place of {found[0].name} on {n} face{'' if n == 1 else 's'} (Ctrl+Z to undo)")
        return True


def purge_all(prj) -> dict:
    """{"components": names, "tags": names, "materials": names} taken out of the design, in one undo step."""
    trial = prj.snapshot()
    would = quick_ops.purge_unused(trial)
    unused = materials.unused(trial)  # with the components gone, what only they had is unused too
    if not any(would.values()) and not unused:
        return {**would, "materials": []}
    prj.checkpoint()
    prj.definitions = [d for d in prj.definitions if d.name not in would["components"]]
    prj.layers = [lay for lay in prj.layers if lay.name not in would["tags"]]
    keys = {m.key for m in unused}
    prj.materials = [t for t in materials.kept_of(prj) if materials.key_of(t) not in keys]
    names = [m.name for m in unused]
    return {**would, "materials": names}
