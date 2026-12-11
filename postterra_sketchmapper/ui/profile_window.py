"""Long profiles in the window: the Profile path tool and the Profile window (only while features.enabled("survey")).

* **Profile path** (mode ``profilepath``): click points over the ground (they snap to corners and survey points like
  the path tools), or type them ("x,y", "@dx,dy", "d<angle"). Enter or a double click ends the path, Esc drops it.
  The finished path is one Profile item (survey/model.py) in ``project.profiles``, one undo step; its terrain is the
  first one the path meets (survey/profile.first_terrain_under). The Profile window then opens on it.
* **Profile window** (☰ Tools › Survey › Profiles…): a tool window with the profile picker, a chart of height against
  chainage (grid, the path's points marked, vertical exaggeration 1, 2, 5 or 10×), a table of chainage and height at
  each path point, *Export CSV…* and, with the "sheets" switch on, *Long profile sheet…*.

How it hooks in: ``ProfileTools`` is a base of ``SurveyTools`` (ui/survey_tools.py), so it is a window part. It takes
over ``_cad_click`` (gui.click_at's first stop: a click in this mode is a path point), ``_ext_tools_move`` (the
preview), ``_ext_tools_mode_changed``, ``_ext_finish`` (Enter), ``_ext_typed`` and ``_tool_busy`` (Esc), each
handing on to the next part with super(). No gui.py edit.
"""
from __future__ import annotations

import time

import numpy as np

from .. import features
from ..survey import model as sm

PROFILE_MODE = "profilepath"
PROFILE_STEP = 1.0  # m between samples (plus every triangle crossing and every path point)
EXAGGERATIONS = (1, 2, 5, 10)
PREVIEW = "profile_preview"
HINT = ("Profile path: click points over the ground (or type x,y) · Enter or a double click ends it · "
        "Esc drops it")


def _on() -> bool:
    return features.enabled("survey")


# ---------------------------------------------------------------------------------------------- module entry points
def start_profile_path(win):
    """☰ Tools › Survey › Profile path."""
    if not _on():
        return None
    if not win.terrains():
        win._hint("Profile path: make a ground first (☰ Tools › Survey or Sandbox)")
        return False
    win.set_mode(PROFILE_MODE)
    return True


def open_profiles(win, profile_id=None):
    """☰ Tools › Survey › Profiles…: the Profile window (one per main window) on *profile_id*, else the last one."""
    if not _on():
        return None
    if not sm.profiles_from_dicts(win.project.profiles):
        win._hint("Profiles: none yet · ☰ Tools › Survey › Profile path draws one")
        return None
    w = getattr(win, "_profile_window", None)
    if w is None:
        w = win._profile_window = ProfileWindow(win)
    w.refresh(profile_id)
    w.show()
    w.raise_()
    return w


def after_redraw(win):
    """The view was drawn again (undo, redo, open, new, an edit): an open Profile window follows the project."""
    w = getattr(win, "_profile_window", None)
    if w is not None and w.isVisible():
        w.project_changed()


def profile_data(win, prof: sm.Profile):
    """(ProfileData, terrain name) for *prof* on its terrain, or (None, why not)."""
    from ..survey.profile import first_terrain_under, sample_profile

    m = win.project.model(prof.terrain_id) if prof.terrain_id is not None else None
    if m is None:  # its ground went: the first one under the path now
        terrains = [(t.id, *win._model_mesh(t)) for t in win.terrains()]
        tid = first_terrain_under(terrains, prof.path)
        m = win.project.model(tid) if tid is not None else None
    if m is None:
        return None, "The path is not over any ground"
    V, F = win._model_mesh(m)
    try:
        return sample_profile(V, F, prof.path, PROFILE_STEP), m.name
    except ValueError as e:
        return None, str(e)


# ---------------------------------------------------------------------------------------------- the window part
class ProfileTools:
    _profile_pts: list = []
    _profile_last = None  # (time, x, y) of the last click: a second one there soon after ends the path

    # ---- the tool
    def profile_add_point(self, p) -> bool:
        """A point of the path (world xyz; only its plan position counts)."""
        if p is None:
            return False
        p = np.asarray(p, float).reshape(3)
        pts = list(self._profile_pts)
        if pts and np.linalg.norm(p[:2] - pts[-1][:2]) < 1e-6:
            return False
        pts.append(p)
        self._profile_pts = pts
        self._profile_preview()
        n = len(pts)
        self.statusBar().showMessage(f"Profile path: {n} point{'s' if n > 1 else ''} · Enter or a double click "
                                     "ends it · Esc drops it")
        return True

    def profile_click_at(self, x, y) -> bool:
        from PySide6 import QtWidgets

        now = time.monotonic()
        last, self._profile_last = self._profile_last, (now, x, y)
        gap = QtWidgets.QApplication.doubleClickInterval() / 1000.0
        if (last is not None and now - last[0] <= gap and abs(x - last[1]) + abs(y - last[2]) <= 4
                and len(self._profile_pts) >= 2):
            self._profile_last = None
            return self.profile_finish()
        return self.profile_add_point(self._profile_point(x, y))

    def _profile_point(self, x, y):
        p = self._tape_point(x, y)  # on the model or ground, onto a survey point near the mouse
        snap = getattr(self, "_ext_snap", None)  # corners, edge middles (ui/extension_tools.py)
        return snap(p, x, y) if snap is not None and p is not None else p

    def _profile_preview(self, extra=None):
        from ..gui import lines_mesh

        self.plotter.remove_actor(PREVIEW, render=False)
        pts = [np.asarray(p, float) for p in self._profile_pts]
        if extra is not None:
            pts.append(np.asarray(extra, float))
        if len(pts) >= 2:
            line = np.array(pts) + [0.0, 0.0, 0.05]
            self.plotter.add_mesh(lines_mesh([line]), color="#ff8c00", line_width=3, pickable=False, name=PREVIEW,
                                  reset_camera=False, lighting=False, render=False)
        self.plotter.render()

    def _profile_reset(self):
        self._profile_pts = []
        self._profile_last = None
        if PREVIEW in self.plotter.actors:
            self.plotter.remove_actor(PREVIEW, render=False)

    def profile_finish(self) -> bool:
        """End the path: a Profile item (one undo step) on the first terrain it meets, shown in the Profile window."""
        from ..survey.profile import first_terrain_under

        pts = np.array(self._profile_pts, float).reshape(-1, 3)
        if len(pts) < 2:
            self.statusBar().showMessage("Profile path: click at least two points")
            return False
        path = pts[:, :2]
        terrains = [(m.id, *self._model_mesh(m)) for m in self.terrains()]
        tid = first_terrain_under(terrains, path)
        if tid is None:  # the points stay: the user can add more or Esc
            self._hint("Profile path: that path is not over any ground · add points or Esc to start again")
            return False
        self._profile_reset()
        self.plotter.render()
        prj = self.project
        prj.checkpoint()
        pid = max((int(d.get("id", 0)) for d in prj.profiles if isinstance(d, dict)), default=0) + 1
        prof = sm.Profile(pid, f"Profile {pid}", path, tid)
        prj.profiles.append(prof.to_dict())
        self._after_model_change()
        length = float(np.sum(np.hypot(*np.diff(path, axis=0).T)))
        self.statusBar().showMessage(f"{prof.name}: {length:.2f} m · Ctrl+Z to undo · click a new path or Esc")
        open_profiles(self, pid)
        return True

    # ---- hooks (see the module notes): each hands on with super()
    def _cad_click(self, x, y, ctrl=False) -> bool:
        if self.click_mode == PROFILE_MODE and getattr(self, "_ask", None) is None and _on():
            self.profile_click_at(x, y)
            return True  # a click this tool can't use never falls through to selecting
        return super()._cad_click(x, y, ctrl)

    def _ext_tools_move(self, x, y) -> bool:
        if self.click_mode == PROFILE_MODE and _on():
            if self._profile_pts:
                q = self._profile_point(x, y)
                if q is not None:
                    self._profile_preview(q)
            return True
        return super()._ext_tools_move(x, y)

    def _ext_tools_mode_changed(self, mode):
        super()._ext_tools_mode_changed(mode)
        self._profile_reset()
        if mode == PROFILE_MODE:
            self._hint(HINT)

    def _ext_finish(self) -> bool:
        if self.click_mode == PROFILE_MODE and _on():
            self.profile_finish()  # it says why when it can't: Enter never re-runs a command or opens a group
            return True
        return super()._ext_finish()

    def _ext_typed(self, text) -> bool:
        if self.click_mode == PROFILE_MODE and _on() and text:
            from .. import cad

            last = tuple(self._profile_pts[-1]) if self._profile_pts else None
            try:
                x, y, _z = cad.parse_point(text, last)
            except cad.CadInputError as e:
                self.statusBar().showMessage(str(e))
                return True
            return self.profile_add_point((x, y, self.project.ground_z())) or True
        return super()._ext_typed(text)

    def _tool_busy(self) -> bool:
        return super()._tool_busy() or (self.click_mode == PROFILE_MODE and bool(self._profile_pts))


# ---------------------------------------------------------------------------------------------- the window
def _nice_step(span: float, target: int = 6) -> float:
    raw = max(span, 1e-9) / target
    mag = 10 ** np.floor(np.log10(raw))
    for k in (1, 2, 5, 10):
        if k * mag >= raw:
            return float(k * mag)
    return float(10 * mag)


def _chart_class():
    from PySide6 import QtCore, QtGui, QtWidgets
    from PySide6.QtCore import Qt

    class ProfileChart(QtWidgets.QWidget):
        """Height against chainage, true to scale times the vertical exaggeration."""

        def __init__(self, parent=None):
            super().__init__(parent)
            self.data = None
            self.exaggeration = 1
            self.note = ""
            self.setMinimumSize(420, 220)

        def set_data(self, data, exaggeration=1, note=""):
            self.data, self.exaggeration, self.note = data, int(exaggeration), note
            self.update()

        def paintEvent(self, _e):
            p = QtGui.QPainter(self)
            p.setRenderHint(QtGui.QPainter.Antialiasing)
            p.fillRect(self.rect(), QtGui.QColor("white"))
            d = self.data
            ok = d is not None and np.isfinite(d.z).any()
            if not ok:
                p.setPen(QtGui.QColor("#555"))
                p.drawText(self.rect(), Qt.AlignCenter, self.note or "No heights: the path is off the ground")
                p.end()
                return
            ch, z = np.asarray(d.chainage, float), np.asarray(d.z, float)
            L = float(ch[-1]) or 1.0
            zf = z[np.isfinite(z)]
            z0, z1 = float(zf.min()), float(zf.max())
            pad = max(0.5, 0.05 * (z1 - z0))
            z0, z1 = z0 - pad, z1 + pad
            ml, mr, mt, mb = 58, 16, 14, 34
            W, H = max(self.width() - ml - mr, 10), max(self.height() - mt - mb, 10)
            sx = W / L  # px per metre along
            sy = sx * self.exaggeration  # px per metre up
            if (z1 - z0) * sy > H:
                k = H / ((z1 - z0) * sy)
                sx, sy = sx * k, sy * k
            else:  # room to spare: widen the height band so the chart fills the box
                extra = (H / sy - (z1 - z0)) / 2
                z0, z1 = z0 - extra, z1 + extra
            plot_w = L * sx

            def px(c, h):
                return QtCore.QPointF(ml + c * sx, mt + H - (h - z0) * sy)

            # grid and numbers
            font = p.font()
            font.setPointSizeF(8)
            p.setFont(font)
            grid = QtGui.QPen(QtGui.QColor("#dddddd"))
            text = QtGui.QColor("#444")
            sc = _nice_step(L)
            c = 0.0
            while c <= L + 1e-9:
                p.setPen(grid)
                p.drawLine(px(c, z0), px(c, z1))
                p.setPen(text)
                q = px(c, z0)
                p.drawText(QtCore.QRectF(q.x() - 30, q.y() + 2, 60, 14), Qt.AlignHCenter, f"{c:g}")
                c += sc
            sz = _nice_step(z1 - z0, 5)
            h = np.ceil(z0 / sz) * sz
            while h <= z1 + 1e-9:
                p.setPen(grid)
                p.drawLine(px(0, h), px(L, h))
                p.setPen(text)
                q = px(0, h)
                p.drawText(QtCore.QRectF(2, q.y() - 7, ml - 6, 14), Qt.AlignRight | Qt.AlignVCenter, f"{h:g}")
                h += sz
            p.setPen(QtGui.QPen(QtGui.QColor("#888")))
            p.drawRect(QtCore.QRectF(ml, mt, plot_w, H))
            p.setPen(text)
            p.drawText(QtCore.QRectF(ml, self.height() - 16, plot_w, 14), Qt.AlignHCenter,
                       f"chainage (m) · height (m) · vertical ×{self.exaggeration}")
            # the ground line, broken where the path is off the terrain
            p.setPen(QtGui.QPen(QtGui.QColor("#2e7d32"), 2))
            run = []
            for c, h in zip(ch, z):
                if np.isfinite(h):
                    run.append(px(c, h))
                    continue
                if len(run) > 1:
                    p.drawPolyline(QtGui.QPolygonF(run))
                run = []
            if len(run) > 1:
                p.drawPolyline(QtGui.QPolygonF(run))
            # the path's own points
            p.setPen(QtGui.QPen(QtGui.QColor("#c62828"), 1))
            p.setBrush(QtGui.QColor("#c62828"))
            for n, (c, h) in enumerate(zip(d.vertex_chainage, d.vertex_z), 1):
                q = px(c, h if np.isfinite(h) else z0)
                p.drawEllipse(q, 3.5, 3.5)
                p.drawText(QtCore.QPointF(q.x() + 4, q.y() - 5), str(n))
            p.end()

    return ProfileChart


def _window_class():
    from PySide6 import QtWidgets
    from PySide6.QtCore import Qt

    Chart = _chart_class()

    class _ProfileWindow(QtWidgets.QWidget):
        def __init__(self, win):
            super().__init__(win, Qt.Tool)
            self.win = win
            self.data = None
            self._shown_key = None
            self.setWindowTitle("Long profiles")
            self.resize(720, 520)
            lay = QtWidgets.QVBoxLayout(self)
            top = QtWidgets.QHBoxLayout()
            top.addWidget(QtWidgets.QLabel("Profile"))
            self.picker = QtWidgets.QComboBox()
            self.picker.currentIndexChanged.connect(lambda *_: self._show())
            top.addWidget(self.picker, 1)
            top.addWidget(QtWidgets.QLabel("Vertical exaggeration"))
            self.exaggeration_box = QtWidgets.QComboBox()
            for k in EXAGGERATIONS:
                self.exaggeration_box.addItem(f"{k}×", k)
            self.exaggeration_box.activated.connect(
                lambda i: self.set_exaggeration(self.exaggeration_box.itemData(i)))
            top.addWidget(self.exaggeration_box)
            lay.addLayout(top)
            self.note = QtWidgets.QLabel("")
            lay.addWidget(self.note)
            self.chart = Chart(self)
            lay.addWidget(self.chart, 3)
            self.table = QtWidgets.QTableWidget(0, 3)
            self.table.setHorizontalHeaderLabels(["Point", "Chainage (m)", "Height (m)"])
            self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
            self.table.verticalHeader().setVisible(False)
            self.table.horizontalHeader().setStretchLastSection(True)
            lay.addWidget(self.table, 2)
            row = QtWidgets.QHBoxLayout()
            self.sheet_button = QtWidgets.QPushButton("Long profile sheet…")
            self.sheet_button.setToolTip("A drawing sheet with this long profile")
            self.sheet_button.clicked.connect(lambda: self.make_sheet())
            row.addWidget(self.sheet_button)
            row.addStretch(1)
            csv_btn = QtWidgets.QPushButton("Export CSV…")
            csv_btn.setToolTip("Chainage, height and position of every sample, as a CSV file (comma separated, "
                              "decimal point)")
            csv_btn.clicked.connect(lambda: self.export_csv())
            row.addWidget(csv_btn)
            close = QtWidgets.QPushButton("Close")
            close.clicked.connect(self.close)
            row.addWidget(close)
            lay.addLayout(row)
            self.sheet_button.setVisible(_sheet_fn() is not None)

        # ---- what is shown
        def profiles(self) -> list:
            return sm.profiles_from_dicts(self.win.project.profiles)

        def current(self):
            pid = self.picker.currentData()
            return next((p for p in self.profiles() if p.id == pid), None)

        def refresh(self, profile_id=None):
            """Fill the picker from the project again (after undo, a new path) and show *profile_id*, else the one
            shown before, else the last."""
            profs = self.profiles()
            keep = profile_id if profile_id is not None else self.picker.currentData()
            self.picker.blockSignals(True)
            self.picker.clear()
            for p in profs:
                self.picker.addItem(p.name, p.id)
            i = self.picker.findData(keep) if keep is not None else -1
            self.picker.setCurrentIndex(i if i >= 0 else len(profs) - 1)
            self.picker.blockSignals(False)
            self._show()

        def _show(self):
            self._shown_key = self._key()
            prof = self.current()
            self.table.setRowCount(0)
            if prof is None:
                self.data = None
                self.note.setText("No profiles")
                self.chart.set_data(None, 1, "No profiles")
                return
            ex = prof.exaggeration if prof.exaggeration in EXAGGERATIONS else 1
            self.exaggeration_box.setCurrentIndex(EXAGGERATIONS.index(ex))
            self.data, name = profile_data(self.win, prof)
            if self.data is None:
                self.note.setText(name)
                self.chart.set_data(None, ex, name)
                return
            d = self.data
            self.note.setText(f"On {name} · {float(d.chainage[-1]):.2f} m long · a sample every "
                              f"{PROFILE_STEP:g} m and where the path crosses a triangle edge")
            self.chart.set_data(d, ex)
            self.table.setRowCount(len(d.vertex_chainage))
            for r, (c, h) in enumerate(zip(d.vertex_chainage, d.vertex_z)):
                for col, txt in enumerate((str(r + 1), f"{c:.2f}", f"{h:.2f}" if np.isfinite(h) else "off the ground")):
                    it = QtWidgets.QTableWidgetItem(txt)
                    if col:
                        it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                    self.table.setItem(r, col, it)

        def _key(self):
            prj = self.win.project
            return id(prj), prj._rev, id(prj.profiles), id(prj.models)

        def project_changed(self):
            """After undo, redo, open, new or an edit: show the project as it is now; close when no profile is left."""
            if self._shown_key == self._key():
                return
            if not self.profiles():
                self.close()
                return
            self.refresh()

        # ---- actions
        def set_exaggeration(self, k) -> bool:
            """The vertical exaggeration of the shown profile, kept in it (one undo step)."""
            prof = self.current()
            k = int(k)
            if prof is None or k not in EXAGGERATIONS:
                return False
            if prof.exaggeration != k:
                prj = self.win.project
                prj.checkpoint()
                for d in prj.profiles:
                    if isinstance(d, dict) and d.get("id") == prof.id:
                        d["exaggeration"] = k
            self._show()
            return True

        def export_csv(self, path=None) -> bool:
            from pathlib import Path

            from ..survey.profile import profile_csv

            self._shown_key = None
            self.project_changed()  # sampled again: never the heights of an older state of the project
            prof = self.current()
            if prof is None or self.data is None:
                self.win.statusBar().showMessage("Export CSV: no profile heights to write")
                return False
            if path is None:
                path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export the profile as CSV",
                                                                f"{prof.name}.csv", "CSV files (*.csv)")
                if not path:
                    return False
            try:
                Path(path).write_text(profile_csv(self.data), encoding="utf-8")
            except OSError as e:
                self.win.error(f"Could not write the CSV file: {e}")
                return False
            self.win.statusBar().showMessage(f"{prof.name} saved as {Path(path).name}")
            return True

        def make_sheet(self):
            fn = _sheet_fn()
            self._shown_key = None
            self.project_changed()
            prof = self.current()
            if fn is None or prof is None:
                return None
            try:
                return fn(self.win.project, prof.id)
            except Exception as e:
                self.win.error(f"Could not make the long profile sheet: {e}")
                return None

    return _ProfileWindow


def _sheet_fn():
    """survey.sheet_views.add_profile_sheet when the "sheets" switch is on and that module has it, else None."""
    if not features.enabled("sheets"):
        return None
    import importlib

    try:
        sheet_views = importlib.import_module("postterra_sketchmapper.survey.sheet_views")
    except ImportError:
        return None
    return getattr(sheet_views, "add_profile_sheet", None)


_WINDOW = None


def ProfileWindow(win):  # noqa: N802 - built on first use, so Qt loads only with the window
    global _WINDOW
    if _WINDOW is None:
        _WINDOW = _window_class()
    return _WINDOW(win)
