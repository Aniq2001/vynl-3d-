"""Dimension style: the window where the look of dimensions is chosen, and the drawing of dimensions that have one
(dimension_style.py has the rules). A part of PanelExtras."""
from __future__ import annotations

import numpy as np
from PySide6 import QtGui, QtWidgets

from .. import dimension_style as ds, dimensions as dims, materials, units

SCOPES = (("all", "All dimensions, and new ones"), ("new", "New ones only"), ("chosen", "The selected ones"))


class DimensionStyleBox(QtWidgets.QDialog):
    """Ends, text and colour of dimensions; *win* does the change."""

    def __init__(self, win, style: dict, chosen: int, scope: str = "all"):
        super().__init__(win)
        self.setWindowTitle("Dimension style")
        form = QtWidgets.QFormLayout(self)

        def combo(rows, now):
            c = QtWidgets.QComboBox()
            for k, label in rows.items():
                c.addItem(label, k)
            c.setCurrentIndex(max(0, c.findData(now)))
            return c

        self.ends = combo(ds.ENDS, style["ends"])
        self.size_box = QtWidgets.QSpinBox(minimum=ds.SIZES[0], maximum=ds.SIZES[1], value=int(style["size"]))
        self.unit = combo(ds.UNITS, style["unit"])
        self.decimals = QtWidgets.QSpinBox(minimum=0, maximum=6, value=int(style["decimals"]))
        self.suffix = QtWidgets.QCheckBox("Write the unit behind the number")
        self.suffix.setChecked(style["suffix"])
        self.place = combo(ds.PLACES, style["place"])
        self.colour = QtWidgets.QLineEdit(style["colour"] or "")
        self.colour.setPlaceholderText("As the theme; or #a1b2c3")
        pick = QtWidgets.QPushButton("Pick…")
        pick.clicked.connect(self._pick)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.colour)
        row.addWidget(pick)
        self.scope = combo(dict(SCOPES), scope)
        if not chosen:
            item = self.scope.model().item(self.scope.findData("chosen"))
            item.setEnabled(False)
            item.setText("The selected ones (click a dimension's label first)")
            if scope == "chosen":
                self.scope.setCurrentIndex(0)
        else:
            self.scope.setItemText(self.scope.findData("chosen"), f"The selected ones ({chosen})")
        self.example = QtWidgets.QLabel()
        for label, w in (("Ends", self.ends), ("Text size", self.size_box), ("Unit", self.unit),
                         ("Decimals", self.decimals), ("", self.suffix), ("Text", self.place), ("Colour", row),
                         ("Example", self.example), ("Change", self.scope)):
            form.addRow(label, w)
        self.note = QtWidgets.QLabel()
        self.note.setWordWrap(True)
        form.addRow(self.note)
        box = QtWidgets.QDialogButtonBox()
        ok = box.addButton("OK", QtWidgets.QDialogButtonBox.AcceptRole)
        usual = box.addButton("Usual look", QtWidgets.QDialogButtonBox.ResetRole)
        box.addButton("Cancel", QtWidgets.QDialogButtonBox.RejectRole)
        ok.clicked.connect(self._ok)
        usual.clicked.connect(lambda *_: self._show(ds.USUAL))
        box.rejected.connect(self.reject)
        form.addRow(box)
        self._win = win
        self.unit.currentIndexChanged.connect(self._unit_changed)
        for signal in (self.decimals.valueChanged, self.suffix.toggled):
            signal.connect(lambda *_: self._say_example())
        self._say_example()

    def _show(self, style):
        self.ends.setCurrentIndex(self.ends.findData(style["ends"]))
        self.size_box.setValue(style["size"])
        self.unit.setCurrentIndex(self.unit.findData(style["unit"]))
        self.decimals.setValue(style["decimals"])
        self.suffix.setChecked(style["suffix"])
        self.place.setCurrentIndex(self.place.findData(style["place"]))
        self.colour.setText(style["colour"] or "")

    def _unit_changed(self):
        unit = self.unit.currentData()
        self.decimals.setValue(ds.DECIMALS[units.normalize_unit(self._win.project.display_unit) if unit == "model"
                                           else unit])
        self._say_example()

    def _say_example(self):
        self.example.setText(ds.length_text(3.2004, {**ds.USUAL, **self._raw()}, self._win.project))

    def _pick(self):
        now = materials.rgb_of(self.colour.text()) or (0, 0, 0)
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor(*now), self, "Colour of the dimensions")
        if c.isValid():
            self.colour.setText(c.name())

    def _ok(self):
        if self.colour.text().strip() and materials.rgb_of(self.colour.text()) is None:
            self.note.setText("That is not a colour. Type it like #a1b2c3 or 161, 178, 195, or leave it empty.")
            return
        self.accept()

    def _raw(self) -> dict:
        return {"ends": self.ends.currentData(), "size": self.size_box.value(), "unit": self.unit.currentData(),
                "decimals": self.decimals.value(), "suffix": self.suffix.isChecked(),
                "place": self.place.currentData(), "colour": self.colour.text().strip() or None}

    def chosen_style(self) -> dict:
        """Only what differs from the usual look (so a design left as it was stays so in older versions too)."""
        s = {**self._raw()}
        rgb = materials.rgb_of(s["colour"]) if s["colour"] else None
        s["colour"] = None if rgb is None else materials.hex_of(rgb)
        return {k: v for k, v in s.items() if v != ds.USUAL[k]}


class DimensionPart:
    _px_dim_names = ()  # the actors of styled dimensions

    def _px_dims_picked(self) -> list:
        """Indices of the dimensions meant: the picked label's, else those on the selected things."""
        label = self.selected_label_now()
        if label is not None:
            return [label[1]] if label[0] == "dimension" else []
        bids, mids = self._selection()
        return list(self.project._owned_dimensions(set(bids), set(mids))) if bids or mids else []

    def dimension_style_dialog(self, _text="", scope: str | None = None):
        picked = self._px_dims_picked()
        scope = scope or ("chosen" if picked else "all")
        first = self.project.dimensions[picked[0]] if picked and scope == "chosen" else None
        box = DimensionStyleBox(self, ds.full(self.project, first), len(picked), scope)
        if box.exec() != QtWidgets.QDialog.Accepted:
            return False
        return self.set_dimension_style(box.chosen_style(), box.scope.currentData(), picked)

    def set_dimension_style(self, style: dict, scope: str = "all", picked=None) -> bool:
        """*scope*: "all", "new" or "chosen" (the *picked* ones, else what is selected now)."""
        prj = self.project
        to = (self._px_dims_picked() if picked is None else picked) if scope == "chosen" else scope
        rev = prj._rev
        try:
            ds.put(prj, style, to)
        except ValueError as e:
            self._hint(str(e))
            return False
        if prj._rev != rev:
            self.render_dimensions()
            self._tree_timer.start()
        self._hint("Dimension style changed · Ctrl+Z to undo" if prj._rev != rev else "They look like that already")
        return True

    def _px_dimstyle_typed(self, text="") -> bool:
        """DIMSTYLE, or DIMSTYLE arrow 16 mm 0 above #cc0000: each word changes what it names."""
        words = str(text).lower().replace(",", " ").split()
        if not words:
            return self.dimension_style_dialog()
        style, numbers = dict(ds.of(self.project)), []
        for w in words:
            if w in ("usual", "reset"):
                style = {}
            elif w.rstrip("s") in ds.ENDS or w in ds.ENDS:
                style["ends"] = w if w in ds.ENDS else w.rstrip("s")
            elif w in ("above", "centre", "center"):
                style["place"] = "centre" if w == "center" else w
            elif w in ds.UNITS:
                style["unit"] = w
                style.pop("decimals", None)
            elif w.isdigit():
                numbers.append(int(w))
            elif materials.rgb_of(w) is not None:
                style["colour"] = materials.hex_of(materials.rgb_of(w))
            else:
                self._hint(f"'{w}' is not known here. Type for example: DIMSTYLE arrow mm 0 above 16")
                return False
        for n in numbers:  # up to 6 the decimals, more the size of the text
            style["decimals" if n <= 6 else "size"] = n
        return self.set_dimension_style(style, "all")

    # ---- the view
    def _dimension_lines(self, rows) -> list:
        """As before, or with the ends that were chosen (also while one is being drawn)."""
        if not any(ds.of(self.project, d).get("ends") for d in rows):
            return super()._dimension_lines(rows)
        out = []
        for d in rows:
            s = ds.full(self.project, d)
            lines, _tris = ds.drawn(d, s["ends"], s["size"])
            out += list(lines)
        return out

    def _draw_styled_dimensions(self, rows) -> bool:
        """Draw the dimensions when one of them has a style; False: draw them the usual way. () only clears."""
        for name in self._px_dim_names:
            self.plotter.remove_actor(name, render=False)
        self._px_dim_names = ()
        prj = self.project
        if not any(ds.of(prj, d) for d in rows):
            return False
        from ..gui import lines_mesh
        import pyvista as pv

        vs, names, groups = self.view_style, [], {}
        for d in rows:
            s = ds.full(prj, d)
            lines, tris = ds.drawn(d, s["ends"], s["size"])
            place = s["place"]
            run = np.abs(np.asarray(d["b"], float) - np.asarray(d["a"], float))
            if place == "above" and run[2] > np.hypot(run[0], run[1]):
                place = "usual"  # nothing is above a line that goes up: the text stands beside it
            L, T, labels = groups.setdefault((s["colour"] or vs.label_text, s["size"], place), ([], [], []))
            L += list(lines)
            T += list(tris)
            labels.append((dims.label_point(d), ds.text(prj, d)))
        for k, ((colour, size, place), (L, T, labels)) in enumerate(groups.items()):
            end = f"_{k}" if k else ""  # the first has the usual names
            names.append(f"dimensions{end}")
            self.plotter.add_mesh(lines_mesh(L), color=colour, line_width=1.5, pickable=False, name=names[-1],
                                  reset_camera=False, lighting=False)
            if T:
                names.append(f"dimension_ends{end}")
                P = np.array(T, float).reshape(-1, 3)
                self.plotter.add_mesh(pv.PolyData.from_regular_faces(P, np.arange(len(P)).reshape(-1, 3)),
                                      color=colour, pickable=False, name=names[-1], reset_camera=False,
                                      lighting=False)
            # (a label's own box keeps to the left: the text brings its background along instead)
            more = {"centre": dict(justification_horizontal="center", justification_vertical="center", shape=None,
                                   background_color=vs.label_bg, background_opacity=0.92),
                    "above": dict(justification_horizontal="center", justification_vertical="bottom", shape=None)}
            names.append(f"dimension_labels{end}-labels")  # pyvista adds "-labels"
            written = self.plotter.add_point_labels(
                                          np.array([p for p, _t in labels]), [t + ("\n " if place == "above" else "") for _p, t in labels],
                                          name=f"dimension_labels{end}", font_size=size, text_color=colour,
                                          shape_color=vs.label_bg, shape_opacity=0.92, show_points=False,
                                          always_visible=True, reset_camera=False, **more.get(place, {}))
            if place == "above":  # the empty line under the text keeps it clear of a line that runs aslant
                written.GetMapper().GetInputAlgorithm().GetTextProperty().SetLineSpacing(0.55)
        self._px_dim_names = tuple(names)
        return True

    # ---- Entity Info of a picked dimension
    def _px_dim_entity(self):
        label = self.selected_label_now()
        if label is None or label[0] != "dimension":
            return
        b = QtWidgets.QPushButton("Style…")
        b.setObjectName("EntityDimStyle")
        b.setToolTip("Arrows or ticks, text, unit and colour of this dimension or of all")
        b.clicked.connect(lambda *_: self.dimension_style_dialog(scope="chosen"))
        self.ei_box.addWidget(b)
