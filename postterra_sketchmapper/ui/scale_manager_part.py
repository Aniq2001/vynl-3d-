"""Scale Manager, as IngeTrazo's: a small window that scales what is selected (buildings, models, groups) to typed sizes.

Width, depth and height (in the project's display unit), or a factor, or a percent, each on its own or kept in
proportion (the lock), about a pivot: a point of the box (a 3 x 3 plan picker, at the bottom, middle or top; the
centre), or a point picked in the 3D view (the window steps aside; corners and middles of edges catch; Esc comes back).
Apply is one undo step and the window stays open with the new sizes; Cancel closes it and changes nothing.

Live: while the window is open it follows the selection at once (a new selection, undo / redo, the thing moved,
turned or scaled by another tool, deleted), keeping what is typed while the selection stays the same; and as values
are typed the view shows the scaled box and outlines as a ghost, with the new sizes beside it.

The sums are in scale_manager.py; the stretching itself is stretch.stretch_items (the Scale tool's grips).
"""
from __future__ import annotations

import numpy as np
import pyvista as pv
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import scale_manager as sm

NAME, ALIASES = "scalemanager", "scalemgr"
LABEL = "Scale Manager…"
TIP = "Scale the selection to typed sizes, a factor or a percent, about a pivot you choose"
PRIORITY = 40.0  # before the Scale grips (27) and the window's own clicks (10)
SNAP_PX = 12.0  # a pick this near a box point, a corner or the middle of an edge takes it
PIVOT_RGB, BOX_COLOR, GHOST_COLOR = (255, 120, 0), "#ff7800", "#1e88e5"
PICK_HINT = ("Scale Manager: click the pivot · corners, middles of edges and the box's points catch · "
             "Esc goes back to the window")
AXIS_COLORS = ("#d62728", "#2ca02c", "#1f77b4")  # red, green, blue: the axes the sizes are along
ERROR_STYLE = "color: #c0392b"
MARKS = ("scale_manager_pivot", "scale_manager_box")
GHOSTS = ("scale_manager_ghost", "scale_manager_ghost_shapes", "scale_manager_ghost_labels")
# the 3 x 3 plan picker, as seen from above: back row first, left to right
CELLS = [((-1, 1), "Back left"), ((0, 1), "Back middle"), ((1, 1), "Back right"),
         ((-1, 0), "Left middle"), ((0, 0), "Middle"), ((1, 0), "Right middle"),
         ((-1, -1), "Front left"), ((0, -1), "Front middle"), ((1, -1), "Front right")]
CELL_MARKS = {(-1, 1): "◤", (0, 1): "▲", (1, 1): "◥", (-1, 0): "◀", (0, 0): "●", (1, 0): "▶",
              (-1, -1): "◣", (0, -1): "▼", (1, -1): "◢"}
LABEL_KEYS = ((0, -1, -1), (1, 0, -1), (1, -1, 0))  # where the new width, depth and height are written on the ghost


class ScaleManagerWindow(QtWidgets.QDialog):
    """The Scale Manager window of main window *win* (not modal: the view stays usable)."""

    def __init__(self, win):
        super().__init__(win, Qt.Tool)
        self.win = win
        self.setWindowTitle("Scale Manager")
        self.setObjectName("ScaleManager")
        self.target = ((), ())  # (building ids, model ids) the sizes are of
        self.box = None  # scale_manager.Box of the target
        self.mode = "size"
        self.unit = sm.unit_of(win.project)
        self.cell, self.level = (0, 0), "bottom"  # the middle at the bottom: what stands on the ground stays there
        self.picked = None  # a world point picked in the view: the pivot instead of the box's
        self.last_axis = 0  # the field typed in last (the lock follows it)
        self.touched = set()  # the fields typed in since they were filled (a live refresh leaves them)
        self._put = {}  # axis -> (text, exact value) put in a field: read back exactly, not from rounded text
        self._filling = False
        self._error = False

        lay = QtWidgets.QVBoxLayout(self)
        self.what = QtWidgets.QLabel()
        self.what.setWordWrap(True)
        lay.addWidget(self.what)

        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("Type:"))
        self.mode_box = QtWidgets.QComboBox()
        for m in sm.MODES:
            self.mode_box.addItem(sm.MODE_LABELS[m], m)
        self.mode_box.currentIndexChanged.connect(self._mode_changed)
        top.addWidget(self.mode_box, 1)
        lay.addLayout(top)

        grid = QtWidgets.QGridLayout()
        self.fields, self.now_labels = [], []
        for i, name in enumerate(sm.AXES):
            lab = QtWidgets.QLabel(f"<b style='color:{AXIS_COLORS[i]}'>{name}</b>")
            edit = QtWidgets.QLineEdit()
            edit.setObjectName(f"scale_{name.lower()}")
            edit.textEdited.connect(lambda _t, i=i: self._typed(i))
            edit.returnPressed.connect(self.apply)
            now = QtWidgets.QLabel()
            now.setMinimumWidth(90)
            grid.addWidget(lab, i, 0)
            grid.addWidget(edit, i, 1)
            grid.addWidget(now, i, 2)
            self.fields.append(edit)
            self.now_labels.append(now)
        self.lock = QtWidgets.QCheckBox("Keep proportions")
        self.lock.setToolTip("The lock: change one size and the other two follow")
        self.lock.toggled.connect(self._lock_toggled)
        grid.addWidget(self.lock, 3, 1, 1, 2)
        lay.addLayout(grid)

        piv = QtWidgets.QGroupBox("Pivot (stays still)")
        pl = QtWidgets.QHBoxLayout(piv)
        cells = QtWidgets.QGridLayout()
        cells.setSpacing(2)
        self.cell_group = QtWidgets.QButtonGroup(self)
        self.cell_buttons = {}
        for n, (cell, tip) in enumerate(CELLS):
            b = QtWidgets.QToolButton(text=CELL_MARKS[cell], checkable=True, toolTip=tip + " (seen from above)")
            b.setFixedSize(26, 26)
            b.clicked.connect(lambda _c=False, cell=cell: self.set_cell(cell))
            self.cell_group.addButton(b, n)
            self.cell_buttons[cell] = b
            cells.addWidget(b, n // 3, n % 3)
        pl.addLayout(cells)
        levels = QtWidgets.QVBoxLayout()
        self.level_buttons = {}
        self.level_group = QtWidgets.QButtonGroup(self)
        for level in ("top", "middle", "bottom"):
            r = QtWidgets.QRadioButton(level.capitalize())
            r.clicked.connect(lambda _c=False, level=level: self.set_level(level))
            self.level_group.addButton(r)
            self.level_buttons[level] = r
            levels.addWidget(r)
        pl.addLayout(levels)
        side = QtWidgets.QVBoxLayout()
        self.centre_btn = QtWidgets.QPushButton("Centre")
        self.centre_btn.setToolTip("The middle of the box, half way up")
        self.centre_btn.clicked.connect(lambda: self.set_box_pivot((0, 0), "middle"))
        self.pick_btn = QtWidgets.QPushButton("Pick in view")
        self.pick_btn.setToolTip("Click a point in the 3D view: it stays still · Esc comes back here")
        self.pick_btn.clicked.connect(lambda: self.win._sm_start_pick())
        side.addWidget(self.centre_btn)
        side.addWidget(self.pick_btn)
        side.addStretch(1)
        pl.addLayout(side)
        lay.addWidget(piv)
        self.pivot_label = QtWidgets.QLabel()
        self.pivot_label.setWordWrap(True)
        lay.addWidget(self.pivot_label)

        self.message = QtWidgets.QLabel()
        self.message.setWordWrap(True)
        lay.addWidget(self.message)
        buttons = QtWidgets.QDialogButtonBox()
        self.apply_btn = buttons.addButton("Apply", QtWidgets.QDialogButtonBox.ApplyRole)
        self.reset_btn = buttons.addButton("Reset", QtWidgets.QDialogButtonBox.ResetRole)
        self.cancel_btn = buttons.addButton(QtWidgets.QDialogButtonBox.Cancel)
        self.apply_btn.setDefault(True)
        self.apply_btn.setToolTip("Scale now (one undo step); the window stays open")
        self.reset_btn.setToolTip("The fields back to the sizes it has now")
        self.cancel_btn.setToolTip("Close without changing anything more")
        self.apply_btn.clicked.connect(self.apply)
        self.reset_btn.clicked.connect(self.fill)
        self.cancel_btn.clicked.connect(self.reject)
        lay.addWidget(buttons)
        self._show_pivot_choice()
        self._show_unit()

    # ---- what is scaled
    def _selected(self) -> tuple:
        bids, mids = self.win._selection()
        return tuple(sorted(int(b) for b in bids)), tuple(sorted(int(m) for m in mids))

    def sync_target(self) -> bool:
        """Take the window's selection when it has one and it changed. True when the target changed."""
        new = self._selected()
        if (new[0] or new[1]) and new != self.target:
            self.target = new
            self.refresh()
            return True
        return False

    def follow(self) -> None:
        """Live: the selection changed, or the project did (undo, redo, another tool, a delete). A new selection
        fills the fields again; the same one keeps what is typed and refreshes the rest; none says so."""
        if self.unit != sm.unit_of(self.win.project):
            self.unit = sm.unit_of(self.win.project)
            self._show_unit()
            self.refresh()
            return
        new = self._selected()
        if new != self.target:
            self.target = new
            self.refresh()
            return
        box = sm.selection_box(self.win.project, *self.target)
        if _same_box(box, self.box):
            return
        if box is None or self.box is None:
            self.refresh()
            return
        self.box = box
        self._show_what()
        keep = {i: self.fields[i].text() for i in self.touched}
        shown = sm.shown(box.sizes, self.mode)
        self._set_values(shown, only=[i for i in range(3) if i not in self.touched])
        for i, text in keep.items():  # what was typed stays as typed
            self.fields[i].setText(text)
        if self.lock.isChecked() and self.last_axis in self.touched:
            self._follow(self.last_axis)
        self.preview()
        self.win._sm_draw_marker()

    def refresh(self) -> None:
        """The box of the target again, and every field with it (what was typed is dropped)."""
        self.box = sm.selection_box(self.win.project, *self.target)
        self._show_what()
        self.fill()
        self.win._sm_draw_marker()

    def _show_what(self) -> None:
        nb, nm = len(self.target[0]), len(self.target[1])
        parts = [f"{nb} building{'s' if nb != 1 else ''}"] * bool(nb) + [f"{nm} model{'s' if nm != 1 else ''}"] * bool(nm)
        if not nb and not nm:
            self.what.setText("Nothing selected · select a building, a model or a group")
        elif self.box is None:
            self.what.setText("Nothing to scale: what is selected is on a locked layer")
        else:
            size = " x ".join(sm.length_text(v, self.unit) for v in self.box.sizes)
            self.what.setText(f"Scaling {' and '.join(parts)} · now {size}"
                              + (f" · along its walls ({self.box.turn:.1f}°)" if abs(self.box.turn) > 1e-6 else ""))
        self.apply_btn.setEnabled(self.box is not None)
        for e in self.fields:
            e.setEnabled(self.box is not None)
        sizes = self.box.sizes if self.box is not None else None
        for i, lab in enumerate(self.now_labels):
            lab.setText("" if sizes is None else "now " + sm.length_text(sizes[i], self.unit))

    def _show_unit(self) -> None:
        self.mode_box.setItemText(0, f"Sizes ({sm.UNIT_SHORT.get(self.unit, self.unit)})")

    def fill(self) -> None:
        """The fields as they read before anything is typed: the sizes now, factor 1 or 100 %."""
        self.touched = set()
        if self.box is None:
            self._set_values([0.0, 0.0, 0.0])
            for e in self.fields:
                e.clear()
            self._put = {}
        else:
            self._set_values(sm.shown(self.box.sizes, self.mode))
        self.say("")
        self.preview()

    def _set_values(self, values, only=None) -> None:
        self._filling = True
        try:
            for i, (e, v) in enumerate(zip(self.fields, values)):
                if only is not None and i not in only:
                    continue
                text = sm.fmt(v, self.mode, self.unit)
                e.setText(text)
                self._put[i] = (text, float(v))
        finally:
            self._filling = False

    def values(self) -> list:
        """The three values (sizes in metres): a field left as it was put reads its exact value, not its rounded
        text. ValueError naming the field that can't be read."""
        return [self.value(i) for i in range(3)]

    def value(self, i: int) -> float:
        e, put = self.fields[i], self._put.get(i)
        if put is not None and e.text() == put[0]:
            return put[1]
        try:
            return sm.parse(e.text(), self.mode, self.unit)
        except ValueError as err:
            raise ValueError(f"{sm.AXES[i]}: {err}") from None

    def say(self, text: str, error: bool = False) -> None:
        self._error = bool(error)
        self.message.setText(text)
        self.message.setStyleSheet(ERROR_STYLE if error else "")

    # ---- the live preview
    def factors(self):
        """(fx, fy, fz) of what is typed, or raises ValueError saying why it can't be."""
        if self.box is None:
            raise ValueError("Nothing selected")
        return sm.to_factors(self.values(), self.box.sizes, self.mode)

    def preview(self) -> None:
        """The ghost of the scaled box in the view, or the reason there is none."""
        if self.box is None:
            self.win._sm_clear_ghost()
            return
        try:
            f = self.factors()
        except ValueError as e:
            self.say(str(e), error=True)
            self.win._sm_clear_ghost()
            return
        if np.allclose(f, 1.0, atol=1e-9):
            if self._error:
                self.say("")
            self.win._sm_clear_ghost()
            return
        new = sm.scaled_box(self.box, f, self.pivot_local())
        self.say("New size " + " x ".join(sm.length_text(v, self.unit) for v in new.sizes) + " · Apply to make it")
        self.win._sm_draw_ghost(self.box, new, f, self.pivot_local())

    # ---- typing, the lock, the way of typing
    def _typed(self, axis: int) -> None:
        if self._filling:
            return
        self.last_axis = axis
        self.touched.add(axis)
        if self.lock.isChecked():
            self._follow(axis)
        self.preview()

    def _follow(self, axis: int) -> None:
        if self.box is None:
            return
        try:
            v = [self.value(axis) if i == axis else 0.0 for i in range(3)]
        except ValueError:
            return  # half typed: the others follow once it reads
        new = sm.in_proportion(v, self.box.sizes, axis, self.mode)
        self._set_values(new, only=[i for i in range(3) if i != axis])

    def _lock_toggled(self, on: bool) -> None:
        if on:
            self._follow(self.last_axis)
        self.preview()

    def set_mode(self, mode: str) -> None:
        self.mode_box.setCurrentIndex(sm.MODES.index(mode))

    def _mode_changed(self, _index) -> None:
        old, self.mode = self.mode, self.mode_box.currentData()
        if self.box is None or old == self.mode:
            self.fill()
            return
        self.mode, typed = old, None
        try:
            typed = self.values()
        except ValueError:
            pass
        self.mode = self.mode_box.currentData()
        if typed is None:
            self.fill()
        else:
            touched = set(self.touched)
            self._set_values(sm.convert(typed, self.box.sizes, old, self.mode))
            self.touched = touched
            self.preview()

    # ---- the pivot
    def set_cell(self, cell) -> None:
        self.set_box_pivot(cell, self.level)

    def set_level(self, level: str) -> None:
        self.set_box_pivot(self.cell, level)

    def set_box_pivot(self, cell, level: str) -> None:
        self.cell, self.level, self.picked = tuple(cell), level, None
        self._show_pivot_choice()

    def set_picked(self, point) -> None:
        self.picked = None if point is None else np.asarray(point, float).reshape(3)
        self._show_pivot_choice()

    def pivot_key(self) -> tuple:
        return sm.pivot_key(self.cell, self.level)

    def pivot_world(self):
        """The pivot in the world, or None without a box."""
        if self.picked is not None:
            return self.picked.copy()
        return None if self.box is None else self.box.to_world(self.box.point(self.pivot_key()))

    def pivot_local(self):
        if self.box is None:
            return None
        return self.box.to_local(self.picked) if self.picked is not None else self.box.point(self.pivot_key())

    def _show_pivot_choice(self) -> None:
        self.cell_group.setExclusive(False)
        for cell, b in self.cell_buttons.items():
            b.setChecked(self.picked is None and cell == self.cell)
        self.cell_group.setExclusive(True)
        self.level_group.setExclusive(False)
        for level, r in self.level_buttons.items():
            r.setChecked(self.picked is None and level == self.level)
        self.level_group.setExclusive(True)
        self.pivot_label.setText("Pivot: " + sm.describe_pivot(self.pivot_key(), self.picked))
        self.win._sm_draw_marker()
        self.preview()

    # ---- apply / cancel
    def apply(self) -> bool:
        """Scale the target to the typed values (one undo step). False, with a line saying why, when it can't."""
        if self.sync_target():
            self.say("The selection changed: these are its sizes. Type the new ones and Apply.")
            return False
        if self.box is None:
            self.refresh()
            if self.box is None:
                self.say("Select a building, a model or a group first (not on a locked layer).", error=True)
                return False
        try:
            f = self.factors()
        except ValueError as e:
            self.say(str(e), error=True)
            return False
        if np.allclose(f, 1.0, atol=1e-9):
            self.say("Those are the sizes it has: nothing to change.")
            return False
        old = self.box.sizes.copy()
        try:
            new = sm.apply(self.win.project, *self.target, self.box, f, self.pivot_local())
        except ValueError as e:
            self.say(str(e), error=True)
            return False
        self.win._after_model_change()
        self.refresh()
        if new is not None:
            now = " x ".join(sm.length_text(v, self.unit) for v in new.sizes)
            was = " x ".join(sm.length_text(v, self.unit) for v in old)
            text = f"Scaled to {now} (was {was}) · Ctrl+Z undoes it"
            self.say(text)
            self.win.statusBar().showMessage("Scale Manager: " + text)
        return True

    def reject(self) -> None:
        self.win._sm_end_pick(None, show=False)
        super().reject()

    # ---- the window coming and going
    def showEvent(self, e) -> None:
        super().showEvent(e)
        if not getattr(self.win, "_sm_picking", False):
            self.follow()
            self.preview()

    def hideEvent(self, e) -> None:
        super().hideEvent(e)
        if not getattr(self.win, "_sm_picking", False):
            self.win._sm_clear_marker()

    def eventFilter(self, obj, e) -> bool:
        """While a pivot is picked in the view: Esc comes back to the window (nothing else sees it)."""
        if getattr(self.win, "_sm_picking", False) and e.type() in (QtCore.QEvent.KeyPress, QtCore.QEvent.ShortcutOverride):
            if e.key() == Qt.Key_Escape:
                e.accept()
                if e.type() == QtCore.QEvent.KeyPress:
                    self.win._sm_end_pick(None)
                return True
        return False


def _same_box(a, b) -> bool:
    if a is None or b is None:
        return a is b
    return (abs(a.turn - b.turn) < 1e-9 and np.allclose(a.lo, b.lo, atol=1e-9)
            and np.allclose(a.hi, b.hi, atol=1e-9))


class ScaleManagerPart:
    _sm_window = None
    _sm_picking = False
    _sm_obs = None  # VTK observers while picking
    _sm_eat_release = False  # a press taken while picking: its release picks
    _sm_follow_due = False  # a live refresh is waiting for the next turn of the event loop

    def _install_scale_manager(self) -> tuple:
        tools = self._menu_named("Tools")
        act = QtGui.QAction(LABEL, self, toolTip=TIP)
        act.setProperty("tablerIcon", "arrows-maximize")
        act.triggered.connect(lambda *_: self.open_scale_manager())
        acts = tools.actions() if tools is not None else []
        scale = next((a for a in acts if not a.isSeparator() and a.text().replace("&", "") == "Scale"), None)
        if tools is not None:
            at = acts.index(scale) + 1 if scale is not None else len(acts)
            tools.insertAction(acts[at] if at < len(acts) else None, act)
        self._sm_action = act
        return [(NAME, ALIASES, TIP + ".", LABEL.rstrip("…"))], {NAME: lambda _t="": self.open_scale_manager()}

    def open_scale_manager(self) -> ScaleManagerWindow | None:
        """Open (or bring forward) the Scale Manager for what is selected."""
        bids, mids = self._selection()
        dlg = self._sm_window
        if not bids and not mids and (dlg is None or not dlg.isVisible()):
            self.statusBar().showMessage("Scale Manager: select a building, a model or a group first")
            return None
        if dlg is None:
            dlg = self._sm_window = ScaleManagerWindow(self)
            dlg.finished.connect(lambda *_: self._sm_clear_marker())
            lst = getattr(self, "bld_list", None)  # a click on a building (models: _model_selection_changed)
            if lst is not None:
                lst.itemSelectionChanged.connect(self._sm_follow_soon)
        dlg.show()
        dlg.follow()
        dlg.raise_()
        dlg.activateWindow()
        return dlg

    # ---- live: the window follows the selection and the project
    def _model_selection_changed(self):
        """After each selection of models, change, undo and redo (gui._after_model_change): the open Scale Manager
        follows."""
        super()._model_selection_changed()
        self._sm_follow_soon()

    def _sm_follow_soon(self) -> None:
        dlg = getattr(self, "_sm_window", None)
        if dlg is None or not dlg.isVisible() or self._sm_picking:
            return
        if getattr(self, "synchronous", False):
            dlg.follow()
        elif not self._sm_follow_due:  # several hooks in one go: one refresh
            self._sm_follow_due = True
            QtCore.QTimer.singleShot(0, self._sm_follow_now)

    def _sm_follow_now(self) -> None:
        self._sm_follow_due = False
        dlg = self._sm_window
        if dlg is not None and dlg.isVisible() and not self._sm_picking:
            dlg.follow()

    # ---- picking the pivot in the view
    def _sm_start_pick(self) -> None:
        dlg = self._sm_window
        if dlg is None or self._sm_picking:
            return
        iren = getattr(getattr(self.plotter, "iren", None), "interactor", None)
        self._sm_picking = True
        self._sm_eat_release = False
        if iren is not None:
            self._sm_obs = {
                "press": iren.AddObserver("LeftButtonPressEvent", self._sm_vtk_press, PRIORITY),
                "move": iren.AddObserver("MouseMoveEvent", self._sm_vtk_move, PRIORITY),
                "release": iren.AddObserver("LeftButtonReleaseEvent", self._sm_vtk_release, PRIORITY),
            }
        QtWidgets.QApplication.instance().installEventFilter(dlg)
        dlg.hide()
        self.statusBar().showMessage(PICK_HINT)
        self._sm_draw_marker()

    def _sm_end_pick(self, point, show: bool = True) -> None:
        """The pick is over: *point* (world) becomes the pivot, None keeps the one there was. The window comes back."""
        dlg = self._sm_window
        if not self._sm_picking:
            return
        self._sm_picking = False
        iren = getattr(getattr(self.plotter, "iren", None), "interactor", None)
        for oid in (self._sm_obs or {}).values():
            if iren is not None:
                iren.RemoveObserver(oid)
        self._sm_obs = None
        app = QtWidgets.QApplication.instance()
        if dlg is not None:
            app.removeEventFilter(dlg)
            if point is not None:
                dlg.set_picked(point)
            if show:
                dlg.show()
                dlg.raise_()
                dlg.activateWindow()
        self.statusBar().showMessage("Scale Manager: pivot " + (sm.describe_pivot(dlg.pivot_key(), dlg.picked)
                                                                 if dlg is not None else ""))
        self._sm_draw_marker()

    def _sm_point_at(self, x, y):
        """The point under the mouse for a pivot: a point of the box, a corner or the middle of an edge near it, else
        on what it is over, else on the ground. None when it is on nothing."""
        ren = self._renderer_at(x, y)
        cands = []
        dlg = self._sm_window
        if dlg is not None and dlg.box is not None:
            box = dlg.box
            cands.append(np.array([box.to_world(box.point((i, j, k)))
                                   for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)]))
        try:
            snap = self._pp_scene_near(x, y, SNAP_PX)
            for pts in (snap.endpoints, snap.midpoints):
                if len(pts):
                    cands.append(np.asarray(pts, float).reshape(-1, 3))
        except Exception:  # noqa: BLE001 - no scene points: the surface still gives one
            pass
        if cands:
            from .sketchup_extras import project_to_display

            pts = np.vstack(cands)
            xy, front = project_to_display(ren, pts)
            gap = np.where(front, np.hypot(xy[:, 0] - x, xy[:, 1] - y), np.inf)
            k = int(np.argmin(gap))
            if gap[k] <= SNAP_PX:
                return pts[k].copy()
        hit = self._model_hit(x, y)
        if hit is not None and hit.get("pos") is not None:
            return np.asarray(hit["pos"], float).reshape(3)
        g = self._ground_point(x, y)
        return None if g is None else np.asarray(g, float).reshape(3)

    def _sm_pick_at(self, x, y) -> bool:
        """A click while picking: True when it gave the pivot."""
        p = self._sm_point_at(x, y)
        if p is None:
            self.statusBar().showMessage("Scale Manager: that is on nothing · click on the model or the ground · Esc "
                                         "goes back")
            return False
        self._sm_end_pick(p)
        return True

    def _sm_abort(self, name) -> None:
        self.plotter.iren.interactor.GetCommand(self._sm_obs[name]).SetAbortFlag(1)

    def _sm_vtk_press(self, obj, _event):
        if not self._sm_picking:
            return
        self._sm_abort("press")  # no selecting, drawing or turning the view with this click
        self._sm_eat_release = True

    def _sm_vtk_move(self, obj, _event):
        if not self._sm_picking:
            return
        x, y = obj.GetEventPosition()
        p = self._sm_point_at(x, y)
        if p is not None:
            self._sm_draw_marker(p)

    def _sm_vtk_release(self, obj, _event):
        """The click's release takes the point (the window's own release never sees it)."""
        if not self._sm_picking or not self._sm_eat_release:
            return
        self._sm_eat_release = False
        self._sm_abort("release")
        x, y = obj.GetEventPosition()
        self._sm_pick_at(x, y)

    # ---- the pivot, the box and the ghost in the view
    def _sm_draw_marker(self, hover=None) -> None:
        pl = getattr(self, "plotter", None)
        dlg = self._sm_window
        if pl is None or dlg is None:
            return
        p = hover if hover is not None else dlg.pivot_world()
        if p is None or not (dlg.isVisible() or self._sm_picking):
            self._sm_clear_marker()
            return
        cloud = pv.PolyData(np.asarray(p, float).reshape(1, 3))
        pl.add_mesh(cloud, color=PIVOT_RGB, point_size=16, render_points_as_spheres=True, name=MARKS[0],
                    pickable=False, reset_camera=False, lighting=False, render=False)
        if dlg.box is not None:
            corners, lines = sm.box_lines(dlg.box)
            pl.add_mesh(pv.PolyData(corners, lines=lines), color=BOX_COLOR, line_width=1.5, name=MARKS[1],
                        pickable=False, reset_camera=False, lighting=False, render=False)
        else:
            pl.remove_actor(MARKS[1], render=False)
        pl.render()

    def _sm_draw_ghost(self, box, new, f, pivot_local) -> None:
        """The scaled box, the scaled outlines and the new sizes, drawn over the model."""
        pl = getattr(self, "plotter", None)
        dlg = self._sm_window
        if pl is None or dlg is None:
            return
        corners, lines = sm.box_lines(new)
        pl.add_mesh(pv.PolyData(corners, lines=lines), color=GHOST_COLOR, line_width=2.5, name=GHOSTS[0],
                    pickable=False, reset_camera=False, lighting=False, render=False)
        P, cells = sm.ghost_shapes(self.project, set(dlg.target[0]), set(dlg.target[1]),
                                   sm.stretch_matrix(box, f, pivot_local))
        if len(P):
            pl.add_mesh(pv.PolyData(P, lines=cells), color=GHOST_COLOR, line_width=1.2, opacity=0.7, name=GHOSTS[1],
                        pickable=False, reset_camera=False, lighting=False, render=False)
        else:
            pl.remove_actor(GHOSTS[1], render=False)
        at = np.array([new.to_world(new.point(k)) for k in LABEL_KEYS])
        texts = [f"{n} {sm.length_text(v, dlg.unit)}" for n, v in zip(sm.AXES, new.sizes)]
        self._sm_ghost_texts = texts
        try:
            pl.add_point_labels(at, texts, name=GHOSTS[2], font_size=12, point_size=1, shape_opacity=0.8,
                                always_visible=True, show_points=False, pickable=False, reset_camera=False,
                                render=False)
        except Exception:  # noqa: BLE001 - labels are a help: the ghost shows without them
            pl.remove_actor(GHOSTS[2], render=False)
        pl.render()

    def _sm_clear_ghost(self) -> None:
        pl = getattr(self, "plotter", None)
        self._sm_ghost_texts = None
        if pl is None:
            return
        if any(n in pl.actors for n in GHOSTS):
            for name in GHOSTS:
                pl.remove_actor(name, render=False)
            pl.render()

    def _sm_clear_marker(self) -> None:
        pl = getattr(self, "plotter", None)
        if pl is None:
            return
        for name in (*MARKS, *GHOSTS):
            pl.remove_actor(name, render=False)
        self._sm_ghost_texts = None
        pl.render()
