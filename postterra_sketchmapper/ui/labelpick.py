"""Labels in the 3D view that can be picked: the Measure tool's distances (yellow), the Dimension tool's dimensions and
text labels.

Bug feedback 3 ("Measurement label cannot be selected or erased"): the Measure tool's lines and labels lived on the
window only (a list beside the actors), so the Select tool, the Eraser, Delete and Undo never saw them. They are in
the project now (project.measurements: one undo step each, never saved with the design) and drawn from there
(render_measurements). A label is found by the box its text is drawn in: pyvista's point labels read right and up
from their point, in the render window's DPI (label_box).

* Select: a click on a label picks it (drawn in the selection colour; Entity Info shows it with a Delete button); a
  click anywhere else lets it go. A label is never part of a selection of buildings or models.
* Delete, or the Eraser on a label (or on a measurement's line), removes it; Ctrl+Z brings it back.
"""
from __future__ import annotations

import math

import numpy as np
from PySide6 import QtWidgets

from .. import dimensions as dims

MEASURE_COLOUR = "#ffe14d"
MEASURE_FONT, DIMENSION_FONT, TEXT_FONT = 14, 13, 14  # the font sizes each kind is drawn in
LABEL_MARGIN = 3  # pixels round the text (pyvista's add_point_labels margin)
PICK_PIXELS = 4  # a click this close to a label's box picks it
LINE_PIXELS = 6  # ... or this close to a measurement's line
KIND_NAMES = {"measure": "Measurement", "dimension": "Dimension", "text": "Text label", "guide": "Guide",
              "gpoint": "Guide point"}  # guides: the Measure tool's construction lines and points


def text_size(text: str, font_size: int, dpi: int) -> tuple[float, float]:
    """Width and height in pixels of *text* drawn as a label of *font_size* (Arial, as pyvista's theme) at *dpi*."""
    try:
        import vtkmodules.vtkRenderingFreeType  # noqa: F401  (the fonts the text renderer measures with)
        from vtkmodules.vtkRenderingCore import vtkTextProperty, vtkTextRenderer

        tp = vtkTextProperty()
        tp.SetFontSize(int(font_size))
        tp.SetFontFamilyToArial()
        bb = [0, 0, 0, 0]
        tr = vtkTextRenderer.GetInstance()
        if tr is not None and tr.GetBoundingBox(tp, str(text), bb, int(dpi)):
            return float(bb[1] - bb[0]), float(bb[3] - bb[2])
    except (ImportError, AttributeError, TypeError):
        pass
    k = float(dpi) / 72.0  # no text renderer: about as wide as Arial
    return 0.62 * font_size * len(str(text)) * k, 1.0 * font_size * k


def label_box(anchor, text: str, font_size: int, dpi: int) -> tuple[float, float, float, float]:
    """(x0, x1, y0, y1) in display pixels of a label drawn at display point *anchor*: its text reads right and up
    from the point (left and bottom justified, pyvista's default), with the margin round it."""
    w, h = text_size(text, font_size, dpi)
    x, y = float(anchor[0]), float(anchor[1])
    return x - LABEL_MARGIN, x + w + LABEL_MARGIN, y - LABEL_MARGIN, y + h + LABEL_MARGIN


def box_distance(box, x: float, y: float) -> float:
    """Pixels from (x, y) to the box (0 inside it)."""
    x0, x1, y0, y1 = box
    return math.hypot(max(x0 - x, 0.0, x - x1), max(y0 - y, 0.0, y - y1))


def segment_distance(p, a, b) -> float:
    p, a, b = (np.asarray(v, float) for v in (p, a, b))
    seg = b - a
    t = float(np.clip(np.dot(p - a, seg) / max(float(np.dot(seg, seg)), 1e-12), 0.0, 1.0))
    return float(np.linalg.norm(p - (a + seg * t)))


class LabelPick:
    """MainWindow's part for the labels above: gui.py hands it the Select clicks, Delete and the redraws, the Eraser
    (ui/sketchtools.py) and Entity Info (ui/tray.py) ask it first."""

    _label_pick = None  # (kind, index, the undo state it was picked in): any change or undo lets it go

    # ------------------------------------------------------------------ the Measure tool's distances
    @property
    def measurements(self) -> list:
        """The Measure tool's distances as (a, b, distance); the project keeps them."""
        out = []
        for m in getattr(getattr(self, "project", None), "measurements", ()):
            a, b = np.asarray(m["a"], float), np.asarray(m["b"], float)
            out.append((a, b, float(np.linalg.norm(b - a))))
        return out

    def _measures_shown(self) -> bool:
        act = getattr(self, "show_measures_act", None)
        return act is None or act.isChecked()

    def _add_measurement(self, a, b):
        """A distance measured with the Measure tool (or the DIST command): a yellow line and its label, one undo
        step."""
        if hasattr(self, "show_measures_act") and not self.show_measures_act.isChecked():
            self.show_measures_act.setChecked(True)  # a new measurement shows the hidden ones again
        a, b = np.asarray(a, float), np.asarray(b, float)
        self.project.add_measurement(a, b)
        self.render_measurements()
        dist = float(np.linalg.norm(b - a))
        d = np.abs(b - a)
        self.statusBar().showMessage(f"Distance {dist:.3f} m   (across {d[0]:.2f} · {d[1]:.2f} m, up {d[2]:.2f} m)")

    def _show_measurements(self, _on=None):
        """View > Measurements: the lines and their labels shown or hidden."""
        self.render_measurements()

    def clear_measurements(self, *_args, render=True, undo=True):
        """View > Clear measurements: one undo step (*undo* False: none of its own, as after Resize the model)."""
        prj = getattr(self, "project", None)
        if prj is not None:
            prj.clear_measurements(undo=undo)
        self.render_measurements(render)

    def render_measurements(self, render=True):
        """Draw the project's measurements again (each a yellow line and its label, hidden with View >
        Measurements), then the picked label in the selection colour."""
        from ..gui import lines_mesh

        for name in self._measure_names:
            self.plotter.remove_actor(name, render=False)
        self._measure_names = []
        shown = self._measures_shown()
        for i, (a, b, dist) in enumerate(self.measurements):
            line = self.plotter.add_mesh(lines_mesh([np.vstack([a, b])]), color=MEASURE_COLOUR, line_width=3,
                                         pickable=False, name=f"measure_{i}", reset_camera=False, lighting=False,
                                         render=False)
            label = self.plotter.add_point_labels(np.array([(a + b) / 2]), [f"{dist:.2f} m"],
                                                  name=f"measure_label_{i}", font_size=MEASURE_FONT,
                                                  text_color="black", shape_color=MEASURE_COLOUR, shape_opacity=0.9,
                                                  show_points=False, always_visible=True, reset_camera=False,
                                                  render=False)
            for actor in (line, label):
                actor.SetVisibility(shown)
            self._measure_names += [f"measure_{i}", f"measure_label_{i}-labels"]  # pyvista adds "-labels"
        self._show_label_pick(render=False)
        if render:
            self.plotter.render()

    # ------------------------------------------------------------------ finding a label
    def _label_items(self) -> list:
        """Every label shown now: (kind, index, world point, text, font size, the measured line or None)."""
        prj = self.project
        items = []
        if self._measures_shown():
            for i, (a, b, dist) in enumerate(self.measurements):
                items.append(("measure", i, (a + b) / 2, f"{dist:.2f} m", MEASURE_FONT, (a, b)))
        act = getattr(self, "show_dims_act", None)
        if act is None or act.isChecked():
            for i, d in enumerate(getattr(prj, "dimensions", [])):
                items.append(("dimension", i, np.asarray(dims.label_point(d), float), dims.dimension_text(d),
                              DIMENSION_FONT, None))
        for i, a in enumerate(getattr(prj, "annotations", [])):
            items.append(("text", i, np.asarray(a["point"], float), str(a["text"]), TEXT_FONT, None))
        return items

    def label_at(self, x, y):
        """(kind, index) of the label drawn at display point (x, y) (or the measurement whose line is there), else
        None. Over each other: the label before a line, then the one whose point is nearest."""
        from ..gui import _world_to_display

        items = self._label_items()
        guides = getattr(prj := self.project, "guides", None) or getattr(prj, "guide_points", None)
        if not items and not guides:
            return None
        ren = self._renderer_at(x, y)
        rw = ren.GetRenderWindow()
        dpi = rw.GetDPI() if rw is not None else 72
        ratio = self.plotter.interactor.devicePixelRatioF()
        cam = ren.GetActiveCamera()
        eye, ahead = np.asarray(cam.GetPosition(), float), np.asarray(cam.GetDirectionOfProjection(), float)
        best = None
        for kind, i, p, text, size, line in items:
            if not cam.GetParallelProjection() and float(np.dot(p - eye, ahead)) <= 0:
                continue  # behind the camera: not drawn
            ax, ay = _world_to_display(self.plotter, p, ren)
            d = box_distance(label_box((ax, ay), text, size, dpi), x, y)
            score = None
            if d <= PICK_PIXELS * ratio:
                score = (0, d, math.hypot(x - ax, y - ay))
            elif line is not None:
                sa, sb = (_world_to_display(self.plotter, q, ren) for q in line)
                d = segment_distance((x, y), sa, sb)
                if d <= LINE_PIXELS * ratio:
                    score = (1, d, 0.0)
            if score is not None and (best is None or score < best[0]):
                best = (score, (kind, i))
        if best is None and guides:  # labels and measured lines first: guides run under everything
            best = self._guide_hit(x, y, ren, LINE_PIXELS * ratio)
        return None if best is None else best[1]

    def _guide_hit(self, x, y, ren, tol):
        """(score, ("guide" | "gpoint", index)) of the guide drawn within *tol* pixels of (x, y), else None."""
        from ..gui import _world_to_display

        prj = self.project
        o, d = self._display_ray(x, y)
        best = None
        for i, q in enumerate(getattr(prj, "guide_points", [])):
            q = np.asarray(q, float)
            if float(np.dot(q - o, d)) <= 0:
                continue
            gx, gy = _world_to_display(self.plotter, q, ren)
            dd = math.hypot(x - gx, y - gy)
            if dd <= tol + 3 and (best is None or (0, dd) < best[0]):
                best = ((0, dd), ("gpoint", i))
        for i, g in enumerate(getattr(prj, "guides", [])):
            a = np.array([*np.asarray(g["p"], float)[:2], float(g["z"]) + 0.03])
            u = np.array([*np.asarray(g["u"], float)[:2], 0.0])
            b = float(u @ d)
            if 1.0 - b * b < 1e-9:
                continue  # seen end on
            w = a - o
            s = (b * float(d @ w) - float(u @ w)) / (1.0 - b * b)  # the guide's point nearest the mouse's ray
            q = a + u * s
            if float(np.dot(q - o, d)) <= 0:
                continue
            gx, gy = _world_to_display(self.plotter, q, ren)
            dd = math.hypot(x - gx, y - gy)
            if dd <= tol and (best is None or (1, dd) < best[0]):
                best = ((1, dd), ("guide", i))
        return best

    # ------------------------------------------------------------------ picking one
    def _label_key(self):
        prj = self.project
        return id(prj), id(prj._undo[-1]) if prj._undo else None, len(prj._redo)

    def selected_label_now(self):
        """The picked label as (kind, index); None when nothing is picked, the design changed or was undone since, or
        buildings or models are selected."""
        pick = self._label_pick
        if pick is None:
            return None
        kind, i, key = pick
        if key != self._label_key() or self._has_selection():
            return None
        prj = self.project
        n = {"measure": len(prj.measurements), "dimension": len(prj.dimensions), "text": len(prj.annotations),
             "guide": len(getattr(prj, "guides", ())), "gpoint": len(getattr(prj, "guide_points", ()))}[kind]
        return (kind, i) if 0 <= i < n else None

    def _label_text(self, kind, i) -> str:
        if kind in ("guide", "gpoint"):
            return ""
        return next((it[3] for it in self._label_items() if it[:2] == (kind, i)), "")

    def select_label(self, kind, i) -> bool:
        """Pick label *i* of *kind* ("measure", "dimension" or "text"): nothing else stays selected."""
        self.selected_roof = None
        self.bld_list.clearSelection()
        self._clear_model_selection()
        self._label_pick = (kind, int(i), self._label_key())
        self._show_label_pick()
        self._update_edit_actions()  # Delete is greyed out with nothing selected
        self.statusBar().showMessage(f"Selected {KIND_NAMES[kind].lower()} {self._label_text(kind, i)} · Delete or "
                                     "the Eraser removes it")
        return True

    def select_label_at(self, x, y) -> bool:
        """The Select tool's click: on a label it picks that label; anywhere else a picked label goes (and the click
        goes on to the buildings and models)."""
        hit = self.label_at(x, y)
        if hit is None:
            self.drop_label_pick()
            return False
        return self.select_label(*hit)

    def drop_label_pick(self, render=True):
        """No label picked any more (a click elsewhere, Present)."""
        if self._label_pick is not None:
            self._label_pick = None
            self._show_label_pick(render)
            self._update_edit_actions()

    def _show_label_pick(self, render=True):
        """The picked label drawn over itself in the selection colour."""
        self.plotter.remove_actor("label_selection", render=False)
        sel = self.selected_label_now()
        item = None if sel is None else next((it for it in self._label_items() if it[:2] == sel), None)
        if sel is not None and sel[0] in ("guide", "gpoint"):  # the picked guide in the selection colour
            from ..gui import lines_mesh

            if sel[0] == "guide":
                g = self.project.guides[sel[1]]
                segs = [self._guide_line_points(g["p"], g["u"], g["z"], self._guide_reach())]
            else:
                q = np.asarray(self.project.guide_points[sel[1]], float)
                segs = [np.vstack([q - v, q + v]) for v in np.eye(3) * 0.35]
            self.plotter.add_mesh(lines_mesh(segs), color=self.view_style.highlight, line_width=3,
                                  name="label_selection", pickable=False, reset_camera=False, lighting=False)
        if item is not None:
            self.plotter.add_point_labels(np.array([item[2]]), [item[3]], name="label_selection", font_size=item[4],
                                          text_color="white", shape_color=self.view_style.highlight,
                                          shape_opacity=1.0, show_points=False, always_visible=True,
                                          reset_camera=False, render=False)
        if render:
            self.plotter.render()

    # ------------------------------------------------------------------ removing one
    def delete_label(self, kind, i) -> bool:
        """Remove label *i* of *kind* (one undo step)."""
        prj = self.project
        text = self._label_text(kind, i)
        if kind in ("guide", "gpoint"):
            prj.remove_guide(i, point=kind == "gpoint")
            self.render_guides()
        elif kind == "measure":
            prj.remove_measurement(i)
            self.render_measurements()
        elif kind == "dimension":
            prj.remove_dimension(i)
            self.render_dimensions()
        else:
            prj.remove_annotation(i)
            self.render_annotations()
        self._label_pick = None
        self._show_label_pick()
        self._update_edit_actions()
        self.statusBar().showMessage(f"{KIND_NAMES[kind]} {text} erased (Ctrl+Z to undo)")
        return True

    def delete_selected_label(self) -> bool:
        """Delete key: the picked label, if one is."""
        sel = self.selected_label_now()
        return sel is not None and self.delete_label(*sel)

    def erase_label_at(self, x, y) -> bool:
        """The Eraser's click on a label, or on a measurement's line."""
        hit = self.label_at(x, y)
        return hit is not None and self.delete_label(*hit)

    # ------------------------------------------------------------------ Entity Info
    def _fill_entity_label(self, title, form, box) -> bool:
        """Entity Info for the picked label (ui/tray.py asks here first); False when no label is picked."""
        sel = self.selected_label_now()
        if sel is None:
            return False
        kind, i = sel
        prj = self.project
        title.setText(KIND_NAMES[kind])
        if kind == "measure":
            a, b, dist = self.measurements[i]
            d = np.abs(b - a)
            form.addRow("Length", QtWidgets.QLabel(f"{dist:.3f} m"))
            form.addRow("Across", QtWidgets.QLabel(f"{d[0]:.2f} × {d[1]:.2f} m"))
            form.addRow("Up", QtWidgets.QLabel(f"{d[2]:.2f} m"))
        elif kind == "dimension":
            dm = prj.dimensions[i]
            form.addRow("Length", QtWidgets.QLabel(f"{dims.length(dm):.3f} m"))
            form.addRow("Label", QtWidgets.QLabel(dims.dimension_text(dm)))
        elif kind == "guide":
            g = prj.guides[i]
            form.addRow("Height", QtWidgets.QLabel(f"{float(g['z']):.2f} m"))
        elif kind == "gpoint":
            q = np.asarray(prj.guide_points[i], float)
            form.addRow("Point", QtWidgets.QLabel(f"{q[0]:.2f}, {q[1]:.2f}, {q[2]:.2f} m"))
        else:
            form.addRow("Text", QtWidgets.QLabel(str(prj.annotations[i]["text"])))
        note = QtWidgets.QLabel("Delete or the Eraser removes it · Ctrl+Z brings it back")
        note.setWordWrap(True)
        note.setProperty("muted", True)
        box.addWidget(note)
        row = QtWidgets.QHBoxLayout()
        delete = QtWidgets.QPushButton("Delete")
        delete.clicked.connect(lambda *_: self.delete_selected_label())
        row.addWidget(delete)
        row.addStretch(1)
        box.addLayout(row)
        return True
