"""Entity Info's numbers: volume, solid or not and why not, surface, materials, copies and the length of lines
(entity_facts.py works them out). Small things at once, big ones on a helper thread ("…" meanwhile), and very much
only when asked for, so a click never waits. A part of PanelExtras."""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt

from .. import entity_facts as ef, model_report as mr, units

ROWS = (("length", "Length"), ("surface", "Surface"), ("volume", "Volume"), ("solid", "Solid"),
        ("materials", "Material"))


class EntityPart:
    _px_facts_turn = 0  # each filling in of the panel: an older answer is not shown any more
    _px_facts_job = None

    def _fill_entity(self):
        self._px_facts_turn += 1
        super()._fill_entity()
        self._px_dim_entity()
        bids, mids = self._selection()
        label = getattr(self, "selected_label_now", lambda: None)()
        if (not bids and not mids) or label is not None or getattr(self, "selected_roof", None) is not None:
            return
        form = next((self.ei_box.itemAt(i).layout() for i in range(self.ei_box.count())
                     if isinstance(self.ei_box.itemAt(i).layout(), QtWidgets.QFormLayout)), None)
        if form is None:
            return
        self._px_copies_row(form)
        self._px_component_rows(form)
        self._px_row_entity(form)
        self._px_facts_rows = {}
        for key, title in ROWS:
            w = QtWidgets.QLabel("…")
            w.setObjectName(f"EntityFact_{key}")
            w.setWordWrap(True)
            w.setTextInteractionFlags(Qt.TextSelectableByMouse)
            form.addRow(title, w)
            self._px_facts_rows[key] = w
        self._px_facts_form = form
        self._px_facts_start(list(bids), list(mids))

    def _px_copies_row(self, form):
        g = self._single_group()
        if g is None or not g.is_component:
            return
        here = [x for x in self.project.instances(g.definition)]
        inside = sum(x.parent is not None for x in here)
        text = f"{len(here):,} in the model" + (f", {inside:,} of them inside other groups" if inside else "")
        row = QtWidgets.QLabel(text)
        row.setObjectName("EntityFact_copies")
        row.setWordWrap(True)
        form.addRow("Copies", row)

    def _px_facts_key(self, bids, mids) -> tuple:
        prj = self.project
        return id(prj), prj._rev, frozenset(bids), frozenset(mids)

    def _px_facts_start(self, bids, mids, asked: bool = False):
        prj, key, turn = self.project, self._px_facts_key(bids, mids), self._px_facts_turn
        kept = self.__dict__.setdefault("_px_facts_kept", {})
        if key in kept:
            return self._px_facts_show(kept[key], turn)
        weight = ef.weight(prj, bids, mids)
        many = len(bids) + len(mids) > ef.MANY or weight > ef.MOST
        if many and not asked:
            return self._px_facts_ask(bids, mids)

        def done(facts):
            if len(kept) > 40:
                kept.clear()
            kept[key] = facts
            self._px_facts_show(facts, turn)

        if self.synchronous:
            return done(ef.facts_of(prj, bids, mids))
        if weight <= ef.QUICK and len(bids) + len(mids) <= 5:
            def now():
                if turn == self._px_facts_turn:
                    done(ef.facts_of(prj, bids, mids))
            QtCore.QTimer.singleShot(40, self, now)  # the click is drawn first
            return None

        def later():  # not for every thing passed on the way to the one wanted
            if turn != self._px_facts_turn or self.project is not prj:
                return
            if self._px_facts_job is not None:  # one at a time: the newest one asked for goes next
                self._px_facts_next = later
                return
            from ..gui import _Task

            as_now = prj.snapshot()
            task = self._px_facts_job = _Task(lambda: ef.facts_of(as_now, bids, mids))

            def finish(facts=None):
                self._px_facts_job = None
                if facts is not None:
                    done(facts)
                elif turn == self._px_facts_turn:
                    self._px_facts_show(ef.Facts(), turn)
                after, self._px_facts_next = self.__dict__.get("_px_facts_next"), None
                if after is not None:
                    after()
            task.signals.done.connect(finish)
            task.signals.failed.connect(lambda _msg: finish(None))
            QtCore.QThreadPool.globalInstance().start(task)
        QtCore.QTimer.singleShot(250, self, later)
        return None

    def _px_facts_ask(self, bids, mids):
        """A great deal is selected: the numbers come when they are asked for."""
        rows = self._px_facts_rows
        for w in rows.values():
            self._px_facts_form.removeRow(w)
        rows.clear()
        b = QtWidgets.QPushButton("Work out volume and surface")
        b.setObjectName("EntityFact_ask")

        def go():
            self._px_facts_form.removeRow(b)
            for key, title in ROWS:
                rows[key] = QtWidgets.QLabel("…")
                rows[key].setObjectName(f"EntityFact_{key}")
                rows[key].setWordWrap(True)
                self._px_facts_form.addRow(title, rows[key])
            self._px_facts_start(bids, mids, asked=True)
        b.clicked.connect(lambda *_: QtCore.QTimer.singleShot(0, self, go))
        self._px_facts_form.addRow(b)

    def _px_facts_texts(self, f) -> dict:
        """{row: what it says}; a row that does not apply is left out."""
        unit = getattr(self.project, "display_unit", "m")
        out = {}
        if f.length is not None:
            out["length"] = units.format_length(f.length, unit=unit) + (f" in {f.lines:,} lines" if f.lines > 1 else "")
        if f.surface is not None:
            out["surface"] = units.format_area(f.surface, unit=unit) + (" (one side)" if f.flat else "")
        if f.volume is not None:
            _area, (factor, name) = mr.unit_factors(unit)
            out["volume"] = f"{f.volume * factor:,.3f} {name}"
        if f.solid is not None:
            out["solid"] = "Yes" if f.solid else f"No: {f.why}"
        if f.materials:
            out["materials"] = ", ".join(f.materials[:4]) + (f" and {len(f.materials) - 4} more"
                                                            if len(f.materials) > 4 else "")
        return out

    def _px_facts_show(self, facts, turn):
        if turn != self._px_facts_turn:
            return None
        texts = self._px_facts_texts(facts)
        for key, w in list(self._px_facts_rows.items()):
            if key in texts:
                w.setText(texts[key])
                w.setToolTip(", ".join(facts.materials) if key == "materials" else "")
            else:
                self._px_facts_form.removeRow(w)
                del self._px_facts_rows[key]
        return facts
