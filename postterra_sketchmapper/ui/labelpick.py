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
from PySide6 import QtCore, QtWidgets

from .. import dimension_style
from .. import dimensions as dims
from ..project import guide_endpoints_3d
from .guide_look import HOVER_WIDTH, PICKED_WIDTH

MEASURE_COLOUR = "#ffe14d"
HOVER_COLOUR = "#00e5ff"  # bright cyan hover glow for measurements and guides
MEASURE_FONT, DIMENSION_FONT, TEXT_FONT = 14, 13, 14  # the font sizes each kind is drawn in
LABEL_MARGIN = 3  # pixels round the text (pyvista's add_point_labels margin)
PICK_PIXELS = 7  # a click this close to a label's box picks it
LINE_PIXELS = 10  # ... or this close to a measurement's line
GUIDE_PIXELS = 8  # ... or this close to a thin dashed guide line / guide point
KIND_NAMES = {"measure": "Measurement", "dimension": "Dimension", "text": "Text label", "guide": "Guide",
              "gpoint": "Guide point"}  # guides: the Measure tool's construction lines and points


def _guide_ray_3d(g: dict) -> tuple[np.ndarray, np.ndarray] | None:
    """(origin_3d, unit_dir_3d) for either a 3D guide ``{"p3", "u3"}`` or a legacy 2D guide ``{"p", "u", "z"}``."""
    if g.get("p3") is not None and g.get("u3") is not None:
        a = np.asarray(g["p3"], float).ravel()[:3]
        u = np.asarray(g["u3"], float).ravel()[:3]
    elif "p" in g and "u" in g:
        a = np.array([*np.asarray(g["p"], float).ravel()[:2], float(g.get("z", 0.0)) + 0.03], float)
        u = np.array([*np.asarray(g["u"], float).ravel()[:2], 0.0], float)
    else:
        return None
    un = float(np.linalg.norm(u))
    if un < 1e-9 or not np.all(np.isfinite(a)) or not np.all(np.isfinite(u)):
        return None
    return a, u / un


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
    _guide_picks = None  # (line_indices, point_indices, undo key): several guides selected by a box / lasso
    _measure_picks = None  # (measure_indices, undo key): several measurements selected by Ctrl+click / box / lasso
    _hover_label = None  # (kind, index) currently hovered in Select or Eraser mode
    _hover_label_cursor = False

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
            line = self.plotter.add_mesh(lines_mesh([np.vstack([a, b])]), color=MEASURE_COLOUR, line_width=1.5,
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
        hl = getattr(self, "_hover_label", None)
        if hl is not None and hl[0] == "measure" and (not shown or hl[1] >= len(self.measurements)):
            self._clear_label_hover(render=False)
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
                items.append(("dimension", i, np.asarray(dims.label_point(d), float), dimension_style.text(prj, d),
                              dimension_style.full(prj, d)["size"], None))
        for i, a in enumerate(getattr(prj, "annotations", [])):
            pt = np.asarray(a.get("leader_end", a["point"]), float)
            line = (np.asarray(a["anchor"], float), pt) if a.get("anchor") is not None else None
            items.append(("text", i, pt, str(a["text"]), TEXT_FONT, line))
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
            place = dimension_style.of(self.project, self.project.dimensions[i]).get("place") if kind == "dimension" else None
            if place in ("centre", "above"):  # its text sits round the middle of the line or over it
                w, h = text_size(text, size, dpi)
                ax, ay = ax - w / 2, ay - (h / 2 if place == "centre" else 0)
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
            best = self._guide_hit(x, y, ren, GUIDE_PIXELS * ratio)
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
            ray = _guide_ray_3d(g)
            if ray is None:
                continue
            a, u = ray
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

    def _guide_segment_3d(self, g: dict, reach: float) -> tuple[np.ndarray, np.ndarray]:
        """3D segment endpoints ``(pa, pb)`` for either a 3D guide ``{"p3", "u3"}`` or a legacy 2D guide."""
        if g.get("p3") is not None and g.get("u3") is not None:
            return guide_endpoints_3d(g, reach=reach)
        return self._guide_line_points(g["p"], g["u"], g.get("z", 0.0), reach)

    def guides_in_box(self, ren, rect, crossing: bool = False) -> tuple[list[int], list[int]]:
        """(guide line indices, guide point indices) hit by selection box *rect* (x0, y0, x1, y1) or Lasso polygon.
        Guide lines extend to infinity, so any guide line passing through the box is picked."""
        from shapely.geometry import LineString, Point, box
        from ..gui import _world_to_display

        prj = self.project
        guides = getattr(prj, "guides", [])
        gpoints = getattr(prj, "guide_points", [])
        if not guides and not gpoints:
            return [], []
        b = rect if hasattr(rect, "covers") else box(*rect)
        cam = ren.GetActiveCamera()
        parallel = bool(cam.GetParallelProjection())
        eye = np.asarray(cam.GetPosition(), float)
        ahead = np.asarray(cam.GetDirectionOfProjection(), float)
        near = 0.05
        reach = self._guide_reach() if guides else 0.0
        hit_lines, hit_points = [], []
        for i, g in enumerate(guides):
            try:
                pa, pb = self._guide_segment_3d(g, reach)
            except (KeyError, TypeError, ValueError):
                continue
            if not parallel:
                da = float(np.dot(pa - eye, ahead)) - near
                db = float(np.dot(pb - eye, ahead)) - near
                if da <= 0.0 and db <= 0.0:
                    continue
                if da < 0.0:
                    pa = pa + (pb - pa) * (-da / (db - da))
                elif db < 0.0:
                    pb = pb + (pa - pb) * (-db / (da - db))
            sa = _world_to_display(self.plotter, pa, ren)
            sb = _world_to_display(self.plotter, pb, ren)
            if b.intersects(LineString([sa, sb])):
                hit_lines.append(i)
        for i, q in enumerate(gpoints):
            q = np.asarray(q, float)
            if not parallel and float(np.dot(q - eye, ahead)) <= near:
                continue
            gx, gy = _world_to_display(self.plotter, q, ren)
            if b.covers(Point(gx, gy)) or (crossing and b.intersects(Point(gx, gy).buffer(4.0))):
                hit_points.append(i)
        return hit_lines, hit_points

    def measures_in_box(self, ren, rect, crossing: bool = False) -> list[int]:
        """Measurement indices hit by selection box *rect* ``(x0, y0, x1, y1)`` or Lasso polygon.
        Tests both the projected 2D measurement line ``(sa, sb)`` and its midpoint label box."""
        from shapely.geometry import LineString, box
        from ..gui import _world_to_display

        if not self._measures_shown():
            return []
        ms = self.measurements
        if not ms:
            return []
        b = rect if hasattr(rect, "covers") else box(*rect)
        rw = ren.GetRenderWindow()
        dpi = rw.GetDPI() if rw is not None else 72
        cam = ren.GetActiveCamera()
        parallel = bool(cam.GetParallelProjection())
        eye = np.asarray(cam.GetPosition(), float)
        ahead = np.asarray(cam.GetDirectionOfProjection(), float)
        near = 0.05
        hits = []
        for i, (a, b3, dist) in enumerate(ms):
            matched = False
            pa, pb = a.copy(), b3.copy()
            seg_ok = True
            if not parallel:
                da = float(np.dot(pa - eye, ahead)) - near
                db = float(np.dot(pb - eye, ahead)) - near
                if da <= 0.0 and db <= 0.0:
                    seg_ok = False
                elif da < 0.0:
                    pa = pa + (pb - pa) * (-da / (db - da))
                elif db < 0.0:
                    pb = pb + (pa - pb) * (-db / (da - db))
            if seg_ok:
                sa = _world_to_display(self.plotter, pa, ren)
                sb = _world_to_display(self.plotter, pb, ren)
                seg = LineString([sa, sb])
                if b.intersects(seg) if crossing else b.covers(seg):
                    matched = True
            if not matched:
                mid = 0.5 * (a + b3)
                if parallel or float(np.dot(mid - eye, ahead)) > near:
                    mx, my = _world_to_display(self.plotter, mid, ren)
                    x0, x1, y0, y1 = label_box((mx, my), f"{dist:.2f} m", MEASURE_FONT, dpi)
                    lbox = box(x0, y0, x1, y1)
                    if b.intersects(lbox) if crossing else b.covers(lbox):
                        matched = True
            if matched:
                hits.append(i)
        return hits

    # ------------------------------------------------------------------ picking one / many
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

    def selected_measurements_now(self) -> list[int]:
        """Selected measurement indices, whether picked by click, Ctrl+click toggle, or selection box/lasso."""
        sel = self.selected_label_now()
        if sel is not None:
            return [sel[1]] if sel[0] == "measure" else []
        picks = getattr(self, "_measure_picks", None)
        if picks is None:
            return []
        indices, key = picks
        if key != self._label_key() or self._has_selection():
            return []
        nm = len(getattr(self.project, "measurements", ()))
        return [i for i in indices if 0 <= i < nm]

    def selected_guides_now(self) -> tuple[list[int], list[int]]:
        """Selected (guide line indices, guide point indices), whether picked by click or selection box."""
        sel = self.selected_label_now()
        if sel is not None:
            if sel[0] == "guide":
                return [sel[1]], []
            if sel[0] == "gpoint":
                return [], [sel[1]]
            return [], []
        picks = getattr(self, "_guide_picks", None)
        if picks is None:
            return [], []
        lines, points, key = picks
        if key != self._label_key() or self._has_selection():
            return [], []
        prj = self.project
        ng = len(getattr(prj, "guides", ()))
        np_ = len(getattr(prj, "guide_points", ()))
        return [i for i in lines if 0 <= i < ng], [i for i in points if 0 <= i < np_]

    def _label_text(self, kind, i) -> str:
        if kind in ("guide", "gpoint"):
            return ""
        return next((it[3] for it in self._label_items() if it[:2] == (kind, i)), "")

    def select_label(self, kind, i) -> bool:
        """Pick label *i* of *kind* ("measure", "dimension" or "text"): nothing else stays selected."""
        self.selected_roof = None
        self.bld_list.clearSelection()
        self._clear_model_selection()
        self._guide_picks = None
        self._measure_picks = None
        self._label_pick = (kind, int(i), self._label_key())
        self._show_label_pick()
        self._update_edit_actions()  # Delete is greyed out with nothing selected
        self._refresh_chip()  # (gui.py) the view says what is picked, and what can be done with it
        self.statusBar().showMessage(f"Selected {KIND_NAMES[kind].lower()} {self._label_text(kind, i)} · Delete or "
                                     "the Eraser removes it")
        return True

    def select_measurements(self, indices) -> bool:
        """Pick one or more measurements (e.g. from Ctrl+click or a selection box/lasso)."""
        nm = len(getattr(self.project, "measurements", ()))
        ms = sorted({int(i) for i in indices if 0 <= int(i) < nm})
        if not ms:
            self.drop_label_pick()
            return False
        if len(ms) == 1:
            return self.select_label("measure", ms[0])
        self.selected_roof = None
        self.bld_list.clearSelection()
        self._clear_model_selection()
        self._label_pick = None
        self._guide_picks = None
        self._measure_picks = (tuple(ms), self._label_key())
        self._show_label_pick()
        self._update_edit_actions()
        self._refresh_chip()
        self.statusBar().showMessage(f"Selected {len(ms)} measurement(s) · Delete removes them")
        return True

    def select_guides(self, line_indices, point_indices=()) -> bool:
        """Pick one or more guides / guide points (e.g. from a selection box): nothing else stays selected."""
        prj = self.project
        lines = sorted({int(i) for i in line_indices if 0 <= int(i) < len(getattr(prj, "guides", ()))})
        points = sorted({int(i) for i in point_indices if 0 <= int(i) < len(getattr(prj, "guide_points", ()))})
        if not lines and not points:
            self.drop_label_pick()
            return False
        if len(lines) == 1 and not points:
            return self.select_label("guide", lines[0])
        if not lines and len(points) == 1:
            return self.select_label("gpoint", points[0])
        self.selected_roof = None
        self.bld_list.clearSelection()
        self._clear_model_selection()
        self._label_pick = None
        self._measure_picks = None
        self._guide_picks = (tuple(lines), tuple(points), self._label_key())
        self._show_label_pick()
        self._update_edit_actions()
        self._refresh_chip()
        n = len(lines) + len(points)
        self.statusBar().showMessage(f"Selected {n} guide(s) · Delete removes them")
        return True

    def select_measurements_and_guides(self, measure_indices, line_indices=(), point_indices=()) -> bool:
        """Pick measurements and guides together from a selection box/lasso."""
        prj = self.project
        ms = sorted({int(i) for i in measure_indices if 0 <= int(i) < len(getattr(prj, "measurements", ()))})
        lines = sorted({int(i) for i in line_indices if 0 <= int(i) < len(getattr(prj, "guides", ()))})
        points = sorted({int(i) for i in point_indices if 0 <= int(i) < len(getattr(prj, "guide_points", ()))})
        if not ms:
            return self.select_guides(lines, points)
        if not lines and not points:
            return self.select_measurements(ms)
        self.selected_roof = None
        self.bld_list.clearSelection()
        self._clear_model_selection()
        key = self._label_key()
        self._label_pick = None
        self._measure_picks = (tuple(ms), key)
        self._guide_picks = (tuple(lines), tuple(points), key)
        self._show_label_pick()
        self._update_edit_actions()
        self._refresh_chip()
        ng = len(lines) + len(points)
        self.statusBar().showMessage(f"Selected {len(ms)} measurement(s) and {ng} guide(s) · Delete removes them")
        return True

    def select_label_at(self, x, y, toggle: bool = False) -> bool:
        """The Select tool's click: on a label it picks that label (or with *toggle* adds/removes measurements in
        the highlighted set); anywhere else a picked label goes (and the click goes on to buildings and models)."""
        hit = self.label_at(x, y)
        if hit is None:
            self.drop_label_pick()
            return False
        if toggle and hit[0] in ("measure", "guide", "gpoint"):
            picked = dict(zip(("measure", "guide", "gpoint"),
                              (set(self.selected_measurements_now()), *map(set, self.selected_guides_now()))))
            picked[hit[0]] ^= {int(hit[1])}
            if not any(picked.values()):
                self.drop_label_pick()
                return True
            return self.select_measurements_and_guides(*picked.values())
        return self.select_label(*hit)

    def _label_lit(self, hit) -> bool:
        """Is the measurement, guide or guide point *hit* picked now?"""
        lines, points = self.selected_guides_now()
        return int(hit[1]) in {"measure": self.selected_measurements_now(), "guide": lines, "gpoint": points}[hit[0]]

    def _label_chip_text(self):
        """What the view's hint says about the picked labels and lines (None when none is)."""
        sel = self.selected_label_now()
        if sel is not None:
            size = f" {self._label_text(*sel)}" if sel[0] in ("measure", "dimension") else ""
            more = " · Ctrl+click adds more" if sel[0] in ("measure", "guide", "gpoint") else ""
            return f"{KIND_NAMES[sel[0]]}{size} selected · Delete removes it{more}"
        ng, nm = sum(map(len, self.selected_guides_now())), len(self.selected_measurements_now())
        what = [f"{n} {word}" + ("s" if n > 1 else "") for n, word in ((nm, "measurement"), (ng, "guide")) if n]
        return f"{' and '.join(what)} selected · Delete removes them · Ctrl+click adds or takes out" if what else None

    def drop_label_pick(self, render=True):
        """No label picked any more (a click elsewhere, Present)."""
        if (self._label_pick is not None
                or getattr(self, "_guide_picks", None) is not None
                or getattr(self, "_measure_picks", None) is not None):
            self._label_pick = None
            self._guide_picks = None
            self._measure_picks = None
            self._show_label_pick(render)
            self._update_edit_actions()
            self._refresh_chip()
        self._clear_label_hover(render=False)

    def _clear_label_hover(self, render=True):
        """Clear any live hover highlight over measurements or guides and restore the cursor."""
        had_actor = "label_hover_line" in getattr(self.plotter, "actors", {})
        if had_actor:
            self.plotter.remove_actor("label_hover_line", render=False)
        had_hover = getattr(self, "_hover_label", None) is not None
        self._hover_label = None
        if had_actor:
            self._guides_plain()  # the one that was lit is black again
        if getattr(self, "_hover_label_cursor", False):
            self._hover_label_cursor = False
            interactor = getattr(getattr(self, "plotter", None), "interactor", None)
            if interactor is not None:
                interactor.unsetCursor()
        if render and (had_actor or had_hover):
            self.plotter.render()

    def _hover_label_update(self, x, y, render=True) -> bool:
        """Live hover highlight on measurements and guides in Select and Eraser modes."""
        if getattr(self, "click_mode", None) not in ("select", "eraser") or getattr(self, "is_presenting", False):
            self._clear_label_hover(render=render)
            return False
        prj = getattr(self, "project", None)
        has_any = prj is not None and (
            (self._measures_shown() and bool(getattr(prj, "measurements", ())))
            or bool(getattr(prj, "guides", ()))
            or bool(getattr(prj, "guide_points", ()))
        )
        if not has_any:
            self._clear_label_hover(render=render)
            return False
        hit = self.label_at(x, y)
        if hit is None or hit[0] not in ("measure", "guide", "gpoint"):
            self._clear_label_hover(render=render)
            return False
        if hit == getattr(self, "_hover_label", None) and "label_hover_line" in self.plotter.actors:
            return True
        if self._label_lit(hit):  # picked already: it keeps the look of a picked one
            if self._hover_label != hit:
                self._clear_label_hover(render=render)
                self._hover_label = hit
                self._hover_hand()
            return True
        from ..gui import lines_mesh

        kind, idx = hit
        segs, dashed = [], []
        if kind == "measure":
            if not 0 <= idx < len(self.measurements):
                self._clear_label_hover(render=render)
                return False
            a, b, _dist = self.measurements[idx]
            segs = [np.vstack([a, b])]
        elif kind == "guide":
            guides = getattr(prj, "guides", ())
            if not 0 <= idx < len(guides):
                self._clear_label_hover(render=render)
                return False
            try:
                dashed = [self._guide_shown_ends(idx)]
            except (KeyError, TypeError, ValueError):
                self._clear_label_hover(render=render)
                return False
        else:
            gpoints = getattr(prj, "guide_points", ())
            if not 0 <= idx < len(gpoints):
                self._clear_label_hover(render=render)
                return False
            q = np.asarray(gpoints[idx], float)
            segs = [np.vstack([q - v, q + v]) for v in np.eye(3) * 0.4]
        self.plotter.remove_actor("label_hover_line", render=False)
        if kind == "measure":
            actor = self.plotter.add_mesh(
                lines_mesh(segs), color=HOVER_COLOUR, line_width=3, name="label_hover_line",
                pickable=False, reset_camera=False, lighting=False, render=False,
            )
            if hasattr(self, "_pull_line_in_front"):
                self._pull_line_in_front(actor)
        else:  # a guide lights up dash for dash (ui/guide_look.py)
            self._guide_dashes_show("label_hover_line", dashed, HOVER_COLOUR, whole=segs, width=HOVER_WIDTH, front=-12.0)
        self._hover_label = hit
        self._hover_hand()
        self._guides_plain()
        if render:
            self.plotter.render()
        return True

    def _hover_hand(self):
        """The pointing hand: a click takes the line under the mouse."""
        interactor = getattr(getattr(self, "plotter", None), "interactor", None)
        if interactor is not None:
            interactor.setCursor(QtCore.Qt.PointingHandCursor)
            self._hover_label_cursor = True

    def _show_label_pick(self, render=True):
        """The picked label(s), measurement line(s) and/or guide(s) drawn over themselves in the selection colour."""
        self.plotter.remove_actor("label_selection", render=False)
        self.plotter.remove_actor("label_selection-labels", render=False)
        self.plotter.remove_actor("label_selection_line", render=False)
        sel = self.selected_label_now()
        ms = self.selected_measurements_now()
        gl, gp = self.selected_guides_now()
        if self._hover_label is not None and self._label_lit(self._hover_label):
            self.plotter.remove_actor("label_hover_line", render=False)  # it was under the mouse when it was picked
        self._guides_plain()
        item = None if sel is None else next((it for it in self._label_items() if it[:2] == sel), None)
        if gl or gp:  # the picked guide(s) in the selection colour, dash for dash (ui/guide_look.py)
            dashed, crosses = [], []
            for idx in gl:
                try:
                    dashed.append(self._guide_shown_ends(idx))
                except (KeyError, TypeError, ValueError):
                    continue
            for idx in gp:
                q = np.asarray(self.project.guide_points[idx], float)
                crosses.extend((q - v, q + v) for v in np.eye(3) * 0.35)
            self._guide_dashes_show("label_selection", dashed, self._guide_picked_ink(), whole=crosses,
                                    width=PICKED_WIDTH, front=-10.0)
        if ms and self._measures_shown():
            from ..gui import lines_mesh

            measures = self.measurements
            valid = [idx for idx in ms if 0 <= idx < len(measures)]
            if valid:
                m_segs = [np.vstack([measures[idx][0], measures[idx][1]]) for idx in valid]
                m_actor = self.plotter.add_mesh(
                    lines_mesh(m_segs), color=self.view_style.highlight, line_width=5,
                    name="label_selection_line", pickable=False, reset_camera=False, lighting=False, render=False,
                )
                if hasattr(self, "_pull_line_in_front"):
                    self._pull_line_in_front(m_actor)
                pts = np.array([(measures[idx][0] + measures[idx][1]) / 2 for idx in valid])
                texts = [f"{measures[idx][2]:.2f} m" for idx in valid]
                self.plotter.add_point_labels(
                    pts, texts, name="label_selection", font_size=MEASURE_FONT,
                    text_color="white", shape_color=self.view_style.highlight,
                    shape_opacity=1.0, show_points=False, always_visible=True,
                    reset_camera=False, render=False,
                )
        elif item is not None and item[0] != "measure":
            self.plotter.add_point_labels(np.array([item[2]]), [item[3]], name="label_selection", font_size=item[4],
                                          text_color="white", shape_color=self.view_style.highlight,
                                          shape_opacity=1.0, show_points=False, always_visible=True,
                                          reset_camera=False, render=False)
        if render:
            self.plotter.render()

    # ------------------------------------------------------------------ removing one / many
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
        self._guide_picks = None
        self._measure_picks = None
        self._clear_label_hover(render=False)
        self._show_label_pick()
        self._update_edit_actions()
        self.statusBar().showMessage(f"{KIND_NAMES[kind]} {text} erased (Ctrl+Z to undo)")
        return True

    def delete_selected_label(self) -> bool:
        """Delete key: the picked label, measurement(s), or guide(s), if any."""
        sel = self.selected_label_now()
        if sel is not None:
            return self.delete_label(*sel)
        ms = self.selected_measurements_now()
        gl, gp = self.selected_guides_now()
        if not ms and not gl and not gp:
            return False
        if ms and (gl or gp):
            n = self.project.remove_measurements_and_guides(ms, gl, gp)
            self._measure_picks = None
            self._guide_picks = None
            self.render_measurements(render=False)
            self.render_guides(render=False)
            self._clear_label_hover(render=False)
            self._show_label_pick()
            self._update_edit_actions()
            self.statusBar().showMessage(f"{n} item(s) erased (Ctrl+Z to undo)")
            return True
        if ms:
            n = self.project.remove_measurements(ms)
            self._measure_picks = None
            self.render_measurements(render=False)
            self._clear_label_hover(render=False)
            self._show_label_pick()
            self._update_edit_actions()
            self.statusBar().showMessage(f"{n} measurement(s) erased (Ctrl+Z to undo)")
            return True
        n = self.project.remove_guides(gl, gp)
        self._guide_picks = None
        self.render_guides(render=False)
        self._clear_label_hover(render=False)
        self._show_label_pick()
        self._update_edit_actions()
        self.statusBar().showMessage(f"{n} guide(s) erased (Ctrl+Z to undo)")
        return True

    def erase_label_at(self, x, y) -> bool:
        """The Eraser's click on a label, or on a measurement's line."""
        hit = self.label_at(x, y)
        return hit is not None and self.delete_label(*hit)

    # ------------------------------------------------------------------ Entity Info
    def _fill_entity_label(self, title, form, box) -> bool:
        """Entity Info for the picked label, measurements, or guides (ui/tray.py asks here first);
        False when none is picked."""
        sel = self.selected_label_now()
        if sel is None:
            ms = self.selected_measurements_now()
            gl, gp = self.selected_guides_now()
            if not ms and not gl and not gp:
                return False
            if ms and (gl or gp):
                title.setText("Measurements & Guides")
                form.addRow("Measurements", QtWidgets.QLabel(f"{len(ms)} measurement(s)"))
                total = sum(self.measurements[idx][2] for idx in ms if 0 <= idx < len(self.measurements))
                form.addRow("Total length", QtWidgets.QLabel(f"{total:.3f} m"))
                form.addRow("Guides", QtWidgets.QLabel(f"{len(gl) + len(gp)} guide(s)"))
            elif ms:
                title.setText("Measurements")
                form.addRow("Selected", QtWidgets.QLabel(f"{len(ms)} measurement(s)"))
                dists = [self.measurements[idx][2] for idx in ms if 0 <= idx < len(self.measurements)]
                form.addRow("Total length", QtWidgets.QLabel(f"{sum(dists):.3f} m"))
                if len(dists) <= 6:
                    form.addRow("Lengths", QtWidgets.QLabel(", ".join(f"{d:.2f} m" for d in dists)))
            else:
                title.setText("Guides")
                form.addRow("Selected", QtWidgets.QLabel(f"{len(gl) + len(gp)} guide(s)"))
            note = QtWidgets.QLabel("Delete removes them · Ctrl+Z brings them back")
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
            if dm.get("kind") == "angle":  # (its length would be the chord between the two sides)
                form.addRow("Angle", QtWidgets.QLabel(dimension_style.text(prj, dm)))
            else:
                form.addRow("Length", QtWidgets.QLabel(f"{dims.length(dm):.3f} m"))
            form.addRow("Label", QtWidgets.QLabel(dimension_style.text(prj, dm)))
        elif kind == "guide":
            g = prj.guides[i]
            if g.get("p3") is not None and g.get("u3") is not None:
                p3 = np.asarray(g["p3"], float).ravel()[:3]
                form.addRow("Origin", QtWidgets.QLabel(f"{p3[0]:.2f}, {p3[1]:.2f}, {p3[2]:.2f} m"))
                form.addRow("Height", QtWidgets.QLabel(f"{float(p3[2]):.2f} m"))
            else:
                form.addRow("Height", QtWidgets.QLabel(f"{float(g.get('z', 0.0)):.2f} m"))
        elif kind == "gpoint":
            q = np.asarray(prj.guide_points[i], float)
            form.addRow("Point", QtWidgets.QLabel(f"{q[0]:.2f}, {q[1]:.2f}, {q[2]:.2f} m"))
        else:
            ann = prj.annotations[i]
            form.addRow("Text", QtWidgets.QLabel(str(ann["text"])))
            ak = ann.get("auto_kind")
            if ak:
                kind_lbl = {"face": "Face area", "edge": "Edge length", "vertex": "3D coordinates",
                            "note": "Note"}.get(ak, str(ak))
                form.addRow("Kind", QtWidgets.QLabel(kind_lbl))
        note = QtWidgets.QLabel("Delete or the Eraser removes it · Ctrl+Z brings it back")
        note.setWordWrap(True)
        note.setProperty("muted", True)
        box.addWidget(note)
        row = QtWidgets.QHBoxLayout()
        if kind in ("text", "dimension") and hasattr(self, "edit_label_text"):  # (ui/inge_tools.py)
            edit_btn = QtWidgets.QPushButton("Edit Text…")
            edit_btn.clicked.connect(lambda _=False, k=kind, idx=i: self.edit_label_text(k, idx))
            row.addWidget(edit_btn)
        delete = QtWidgets.QPushButton("Delete")
        delete.clicked.connect(lambda *_: self.delete_selected_label())
        row.addWidget(delete)
        row.addStretch(1)
        box.addLayout(row)
        return True
