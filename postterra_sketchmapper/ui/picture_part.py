"""Save the view as a big picture or as a drawing of lines (big_picture.py, line_drawing.py), for the main window: File
menu and the typed BIGPICTURE and LINEDRAWING. A part of MoreRealism (ui/more_realism.py)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6 import QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import big_picture, line_drawing, view_shade
from ..soft_shading import SoftShading

EDITING = ("highlight", "dims", "preview", "preview_active", "preview_label", "preview_guide",
           "preview_refs", "preview_angle", "preview_angle_label-labels", "dimension_preview",
           "draw_axes_red", "draw_axes_green", "draw_axes_blue")  # not part of a picture
GROUND = ("ground", "grid", "shadows")
KINDS = "PNG picture (*.png);;JPG picture (*.jpg);;TIFF picture (*.tif)"
PAGES = (("A4 wide", 297.0), ("A3 wide", 420.0), ("A2 wide", 594.0), ("A1 wide", 841.0), ("A4 upright", 210.0))


class PicturePart:
    _rl_picture_last = None

    # ---- a big picture
    def view_picture(self, width, clear: bool = False, ground: bool = True, line: float = 1.0, mark: bool = True,
                     smooth: bool = False, on_tile=None) -> np.ndarray:
        """The 3D view, *width* pixels wide. Raises PictureError."""
        ren = self.main_view.renderer
        self._rl_before_picture(ren)
        names = [*EDITING, *(() if ground else GROUND)]
        out = {a.__this__ for n in names if (a := self.plotter.actors.get(n)) is not None}
        out |= {a.__this__ for a in self._handle_props}
        out |= {a.__this__ for a in self._rl_not_in_picture(clear)}
        if not ground:
            out |= {a.__this__ for a in self._rl_map_actors()}
        marked = self._ml_mark.mark is not None
        if marked:
            out.add(self._ml_mark.actor.__this__)
        soft = self._ml_shade if getattr(self, "_ml_shade", None) is not None and self._ml_shade.active else None
        if getattr(self, "_ml_shade", None) is not None:
            out.add(self._ml_shade.sky.actor.__this__)

        def prepare(win, new):
            shade = view_shade.copy_to(getattr(self, "_view_shade", None), win)
            if ren.GetUseImageBasedLighting() and self._rl_sky is not None:
                self._rl_sky.light_up(new)
            mine = None
            if soft is not None:
                mine = SoftShading()
                mine.apply([new], self._ml_shade_strength, self._ml_shade_size or 20.0)

            def end():
                if shade is not None:
                    shade.off()
                if mine is not None:
                    mine.off()

            return end

        over = 2 if smooth and float(width) <= big_picture.MAX_WIDTH / 2 else 1
        img = big_picture.render(ren, width, clear=clear, line=line, leave_out=out, prepare=prepare, on_tile=on_tile,
                                 over=over, view=self._rl_view_size(),
                                 each=self._rl_sky.place if self._rl_sky is not None else None)
        if mark and marked:
            img = big_picture.put_mark(img, self._ml_mark.mark, self._ml_mark._picture)
        self.plotter.render()
        return img

    def _rl_view_size(self) -> tuple[int, int]:
        """The 3D view in pixels (a window that was never drawn has no size of its own yet)."""
        w, h = self.main_view.renderer.GetSize()
        if w < 2 or h < 2:
            it = self.plotter.interactor
            by = it.devicePixelRatioF()
            w, h = max(2, round(it.width() * by)), max(2, round(it.height() * by))
        return int(w), int(h)

    def _rl_before_picture(self, ren):
        ren.ResetCameraClippingRange()
        if self._rl_photo is not None:
            self._rl_photo_place()
        if self._rl_outline is not None:
            self._rl_outline.place(ren)

    def _rl_not_in_picture(self, clear) -> list:
        """What stands behind the design (a sky, a photo): not with a clear background."""
        return [x.actor for x in (self._rl_sheet, self._rl_sky) if clear and x is not None]

    def _rl_map_actors(self) -> list:
        tiles = getattr(self, "_map_drawn", None)
        return [a for n, a in self.plotter.actors.items() if str(n).startswith("map")] if tiles is not None else []

    def save_big_picture(self, path, width=3840, **look) -> Path | None:
        bar = None
        if not self.synchronous:
            bar = QtWidgets.QProgressDialog("Drawing the picture…", "Stop", 0, 1, self)
            bar.setWindowModality(Qt.WindowModal)
            bar.setMinimumDuration(400)

        def step(done, total):
            if bar is None:
                return True
            bar.setMaximum(total)
            bar.setValue(done)
            return not bar.wasCanceled()

        try:
            if Path(path).suffix.lower() not in big_picture.SUFFIXES:
                raise big_picture.PictureError("Save the picture as .png, .jpg or .tif.")
            img = self.view_picture(width, on_tile=step, **look)
            big_picture.save(img, path)
        except (big_picture.PictureError, OSError, MemoryError) as e:
            self._rl_say(str(e) or "There is not enough memory for a picture this big. Try a smaller width.")
            return None
        finally:
            if bar is not None:
                bar.close()
                bar.deleteLater()
        self._rl_say(f"Picture saved: {path} ({img.shape[1]} × {img.shape[0]} pixels)")
        return Path(path)

    def open_picture_box(self):
        box = PictureBox(self)
        if box.exec() == QtWidgets.QDialog.Accepted:
            look = box.look()
            self._rl_picture_last = dict(look)
            kinds = KINDS.replace(";;JPG picture (*.jpg)", "") if look["clear"] else KINDS
            path, kind = QtWidgets.QFileDialog.getSaveFileName(self, "Save the view as a picture",
                                                               self._rl_file_name(".png"), kinds)
            if path:
                if not Path(path).suffix:
                    path += ".jpg" if "jpg" in kind else ".tif" if "tif" in kind else ".png"
                self.save_big_picture(path, **look)
        box.deleteLater()

    def _rl_file_name(self, ext) -> str:
        now = getattr(self.project, "file_path", None) or getattr(self, "project_path", None)
        base = Path(now) if now else Path.home() / "Documents" / (getattr(self.project, "title", "") or "View")
        return str(base.with_name(base.stem + " view" + ext))

    def _rl_cmd_picture(self, text):
        """BIGPICTURE · BIGPICTURE 6000 C:\\pictures\\house.png · ... clear"""
        words = str(text).split()
        if not words:
            return self.open_picture_box()
        width = 3840
        if words[0].isdigit():
            width = int(words.pop(0))
        clear = bool(words) and words[-1].lower() == "clear"
        if clear:
            words.pop()
        path = " ".join(words).strip('"')
        if not path:
            self._rl_picture_last = dict(self._rl_picture_last or {}, width=width, clear=clear)
            return self.open_picture_box()
        return self.save_big_picture(path, width, clear=clear)

    # ---- a drawing of lines
    def view_lines(self) -> tuple:
        """(the lines in sight in the pixels of the view, (width, height))."""
        ren = self.main_view.renderer
        size = self._rl_view_size()
        cam = ren.GetActiveCamera()
        P, Q = self._back_edge_segments()
        solid, all_, planes = [], [], []
        for actor, o in zip(self.model_actors, self.model_objs):
            mesh = view_shade.actor_mesh(actor)
            if mesh is None:
                continue
            all_.append(mesh)
            see = float(o.opacity) * float(getattr(getattr(o, "pbr", None), "opacity", 1.0))
            if see >= 0.95:
                solid.append(mesh)
            cut = actor.GetMapper().GetClippingPlanes()
            if cut is not None and not planes:
                planes = [(cut.GetItem(i).GetOrigin(), cut.GetItem(i).GetNormal()) for i in range(cut.GetNumberOfItems())]
        flat = bool(cam.GetParallelProjection())
        eye = -np.array(cam.GetDirectionOfProjection()) if flat else cam.GetPosition()
        rims = [line_drawing.outer_edges(*m, eye, flat) for m in all_]
        P = np.vstack([P, *(a for a, _b in rims)])
        Q = np.vstack([Q, *(b for _a, b in rims)])
        V, F = view_shade.merge(solid)
        return line_drawing.tidy(line_drawing.visible_lines(P, Q, V, F, cam, size, planes)), size

    def save_line_drawing(self, path, width_mm: float = 297.0, line_mm: float = 0.25, colour: str = "#1f2328"):
        mark = self._ml_mark.mark
        try:
            if Path(path).suffix.lower() not in (".svg", ".pdf"):
                raise line_drawing.DrawingError("Save the line drawing as .svg or .pdf.")
            lines, size = self.view_lines()
            line_drawing.save(path, lines, size, width_mm=width_mm, line_mm=line_mm, colour=colour,
                              title=getattr(self.project, "title", "") or "Line drawing",
                              mark=mark["text"] if mark and mark["kind"] == "text" else "")
        except (line_drawing.DrawingError, OSError) as e:
            self._rl_say(str(e))
            return None
        self._rl_say(f"Line drawing saved: {path} ({len(lines):,} lines)")
        return Path(path)

    def open_drawing_box(self):
        box = QtWidgets.QDialog(self)
        box.setWindowTitle("Save the view as a line drawing")
        form = QtWidgets.QFormLayout(box)
        page = QtWidgets.QComboBox()
        for name, mm in PAGES:
            page.addItem(f"{name} ({mm:g} mm)", mm)
        line = QtWidgets.QDoubleSpinBox(minimum=0.05, maximum=3.0, singleStep=0.05, value=0.25, suffix=" mm")
        form.addRow("Width of the drawing", page)
        form.addRow("Line thickness", line)
        note = QtWidgets.QLabel("Only the lines you can see. SVG opens in drawing programs and web browsers; PDF prints. "
                                "Both stay sharp at any size.")
        note.setWordWrap(True)
        note.setProperty("muted", True)
        form.addRow(note)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Save | QtWidgets.QDialogButtonBox.Cancel)
        buttons.accepted.connect(box.accept)
        buttons.rejected.connect(box.reject)
        form.addRow(buttons)
        if box.exec() == QtWidgets.QDialog.Accepted:
            path, kind = QtWidgets.QFileDialog.getSaveFileName(
                self, "Save the view as a line drawing", self._rl_file_name(".svg"), "SVG drawing (*.svg);;PDF (*.pdf)")
            if path:
                if not Path(path).suffix:
                    path += ".pdf" if "pdf" in kind else ".svg"
                self.save_line_drawing(path, page.currentData(), line.value())
        box.deleteLater()

    def _rl_cmd_drawing(self, text):
        path = str(text).strip().strip('"')
        return self.save_line_drawing(path) if path else self.open_drawing_box()

    def _rl_picture_menu(self, menu):
        acts = []
        for text, tip, fn in (("Save the view as a picture…", "Up to 8000 pixels wide, with a clear background if you "
                                                               "want", self.open_picture_box),
                              ("Save the view as a line drawing…", "SVG or PDF: only the lines in sight, sharp at any "
                                                                   "size", self.open_drawing_box)):
            act = QtGui.QAction(text, self, toolTip=tip)
            act.triggered.connect(lambda _=False, f=fn: f())
            acts.append(act)
        rows = menu.actions()
        leave = next((a for a in rows if a.text().replace("&", "").split("\t")[0].rstrip("…") in ("Exit", "Quit",
                                                                                                 "Close")), None)
        if leave is not None:
            menu.insertActions(leave, acts)
        else:
            menu.addActions(acts)


class PictureBox(QtWidgets.QDialog):
    def __init__(self, win):
        super().__init__(win)
        self.setWindowTitle("Save the view as a picture")
        last = win._rl_picture_last or {}
        self.view = win._rl_view_size()
        form = QtWidgets.QFormLayout(self)
        row = QtWidgets.QHBoxLayout()
        self.width_box = QtWidgets.QSpinBox(minimum=big_picture.MIN_WIDTH, maximum=big_picture.MAX_WIDTH,
                                            singleStep=100, value=int(last.get("width", 3840)), suffix=" pixels")
        self.width_box.setAccelerated(True)
        row.addWidget(self.width_box, 1)
        for w in (1920, 3840, 8000):
            b = QtWidgets.QPushButton(str(w))
            b.clicked.connect(lambda _=False, w=w: self.width_box.setValue(w))
            row.addWidget(b)
        form.addRow("Width", row)
        self.size_label = QtWidgets.QLabel()
        self.size_label.setProperty("muted", True)
        form.addRow("", self.size_label)
        self.line_box = QtWidgets.QDoubleSpinBox(minimum=0.2, maximum=8.0, singleStep=0.25, suffix=" ×",
                                                 value=float(last.get("line", 1.0)))
        form.addRow("Line thickness", self.line_box)
        self.clear_box = QtWidgets.QCheckBox("Clear background (PNG or TIFF)")
        self.ground_box = QtWidgets.QCheckBox("With the ground and its grid")
        self.mark_box = QtWidgets.QCheckBox("With the watermark")
        self.smooth_box = QtWidgets.QCheckBox("Extra smooth edges (up to 4000 pixels)")
        self.clear_box.setChecked(bool(last.get("clear", False)))
        self.ground_box.setChecked(bool(last.get("ground", True)))
        self.mark_box.setChecked(bool(last.get("mark", True)))
        self.mark_box.setEnabled(win._ml_mark.mark is not None)
        self.smooth_box.setChecked(bool(last.get("smooth", True)))
        for b in (self.clear_box, self.ground_box, self.mark_box, self.smooth_box):
            form.addRow(b)
        self.clear_box.toggled.connect(lambda on: self.ground_box.setChecked(not on))
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Save | QtWidgets.QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        self.width_box.valueChanged.connect(self._say)
        self._say()

    def _say(self, *_):
        w, h = big_picture.size_for(self.width_box.value(), self.view)
        self.size_label.setText(f"{w} × {h} pixels, {w / 300 * 2.54:.0f} × {h / 300 * 2.54:.0f} cm in print at 300 dpi")
        self.smooth_box.setEnabled(w <= big_picture.MAX_WIDTH / 2)

    def look(self) -> dict:
        return {"width": self.width_box.value(), "clear": self.clear_box.isChecked(),
                "ground": self.ground_box.isChecked(), "line": self.line_box.value(),
                "mark": self.mark_box.isChecked(), "smooth": self.smooth_box.isChecked()}
