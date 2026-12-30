"""The size boxes of the selected building can be typed into: a click on a wall's length or on its height turns that
box into a small typing field with the number ready to replace. Enter makes the building that size (a wall: the wall at
its far end moves, Project.set_wall_length); Esc or a click elsewhere leaves it as it was. Curves ("curve 12.30 m",
"around 40.00 m") are only shown, not typed into.

MainWindow._render_dimensions fills self._size_boxes; click_at asks _size_box_click first in the Select tool, and a
press asks _size_box_press first in Move, Rotate and Scale (a Scale grip right under a label keeps the press)."""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from PySide6 import QtCore, QtWidgets

from .. import cad, overlap


LABEL_TOOLS = ("movebld", "rotatebld", "scalebld")  # the size labels take a press in these tools too
WHAT = {"height": "height", "side": "wall's length", "roof_height": "roof's height", "roof_width": "roof's width",
        "roof_length": "roof's length", "roof_pitch": "roof's pitch", "roof_eaves": "roof's overhang",
        "roof_parapet": "parapet's height"}  # a selected roof's labels (ui/roofsel.py) are "roof_..." boxes


class SizeBox(NamedTuple):
    point: np.ndarray  # where the label hangs (world)
    kind: str  # "side" (a straight wall) or "height"
    side: int  # the side of the outline's ring ("side" only)
    value: float
    text: str  # as shown


class _SizeEdit(QtWidgets.QLineEdit):
    """Keys typed here stay here: the window's own one-key shortcuts (Enter finishes a polygon, Esc, tool letters)
    and the 3D view's arrow-key nudge (ui/selectmove.py) would otherwise take them."""
    cancelled = QtCore.Signal()

    def event(self, e):
        if e.type() == QtCore.QEvent.Type.ShortcutOverride and not (
                e.modifiers() & (QtCore.Qt.KeyboardModifier.ControlModifier | QtCore.Qt.KeyboardModifier.AltModifier)):
            e.accept()  # claimed before the window's shortcuts: it comes to keyPressEvent
            return True
        return super().event(e)

    def keyPressEvent(self, e):
        if e.key() == QtCore.Qt.Key.Key_Escape:
            self.cancelled.emit()
            e.accept()
            return
        super().keyPressEvent(e)
        e.accept()  # not passed on to the 3D view behind (Up / Down would nudge the selected building)

    def focusOutEvent(self, e):
        super().focusOutEvent(e)
        self.cancelled.emit()


class SizeBoxes:
    _size_boxes: list = []
    _size_edit = None  # (the typing field, its SizeBox, the building's id) while one is open

    def _label_display(self, point) -> tuple:
        """Where a world point is on the 3D view, in VTK display pixels (as clicks come)."""
        ren = self.plotter.renderer
        ren.SetWorldPoint(*np.asarray(point, float)[:3], 1.0)
        ren.WorldToDisplay()
        x, y, _ = ren.GetDisplayPoint()
        return float(x), float(y)

    def _size_box_at(self, x, y):
        """The size box under display point (x, y), or None. A label is drawn up and to the right of its point.
        In Move, Rotate and Scale a building so small on the screen that its labels hide it keeps the press: else
        there would be nowhere left to take hold of it (zoom in, or use Select, to type its sizes)."""
        rects = self._size_box_rects()
        best = None
        for box, (x0, y0, x1, y1) in rects:
            if x0 <= x <= x1 and y0 <= y <= y1:
                d = abs(x - (x0 + x1) / 2) + abs(y - (y0 + y1) / 2)
                if best is None or d < best[0]:
                    best = (d, box)
        if best is None or (self.click_mode in LABEL_TOOLS and self._size_boxes_hide_building(rects, x, y)):
            return None
        return best[1]

    def _size_box_rects(self) -> list:
        """(size box, its label's rectangle on the view) of each label that can be typed into."""
        s = self.plotter.interactor.devicePixelRatioF()
        out = []
        for box in self._size_boxes:
            if box.kind not in WHAT:  # a curve's length is only shown
                continue
            ax, ay = self._label_display(box.point)
            out.append((box, (ax - 6 * s, ay - 6 * s, ax + (7.5 * len(box.text) + 8) * s, ay + 20 * s)))
        return out

    def _size_boxes_hide_building(self, rects, x, y) -> bool:
        """(x, y) is on the selected building and the labels cover more than half of it."""
        ids = self._selected_building_ids()
        b = self.project.building(ids[0]) if len(ids) == 1 else None
        if b is None:
            return False
        bx0, by0, bx1, by1 = b.polygon.bounds
        z0, z1 = b.base_z, b.base_z + b.height
        px = np.array([self._label_display((u, v, z)) for u in (bx0, bx1) for v in (by0, by1) for z in (z0, z1)])
        (x0, y0), (x1, y1) = px.min(axis=0), px.max(axis=0)
        if not (x0 <= x <= x1 and y0 <= y <= y1):
            return False
        gx, gy = np.meshgrid(np.linspace(x0, x1, 12), np.linspace(y0, y1, 12))
        under = np.zeros(gx.shape, bool)
        for _, (a0, b0, a1, b1) in rects:
            under |= (gx >= a0) & (gx <= a1) & (gy >= b0) & (gy <= b1)
        return float(under.mean()) > 0.5

    def _size_box_press(self, x, y) -> bool:
        """A press on a size label in Move, Rotate or Scale opens its typing field (Select opens it on the click,
        click_at) instead of moving, turning or scaling the building."""
        if self.click_mode not in LABEL_TOOLS or self._roof_dot_at(x, y, press=True) is not None:
            return False  # (a corner or a line of the selected roof under a label: it is dragged, ui/roofdots.py)
        if not self._size_box_click(x, y):
            return False
        self._press_pos = None  # not a click as well: that would draw the labels again and close the field
        return True

    def _size_box_click(self, x, y) -> bool:
        box = self._size_box_at(x, y) if self._size_boxes else None
        if box is None:
            return False
        ids = self._selected_building_ids()
        if len(ids) != 1:
            return False
        self._open_size_box(box, ids[0])
        return True

    def _open_size_box(self, box: SizeBox, bid: int):
        self._close_size_box()
        widget = self.plotter.interactor
        editor = _SizeEdit(widget)
        editor.setText(f"{box.value:.2f}")
        editor.setToolTip("Type the size (e.g. 12, 1250mm, 40ft) and press Enter; Esc leaves it as it is")
        editor.setFixedWidth(90)
        s = widget.devicePixelRatioF()
        ax, ay = self._label_display(box.point)
        qx, qy = ax / s, widget.height() - 1 - ay / s  # the label's point, in the view's own coordinates
        editor.move(int(qx) - 4, int(qy) - editor.sizeHint().height() + 4)
        self._size_edit = (editor, box, bid)
        editor.returnPressed.connect(self._apply_size_box)
        editor.cancelled.connect(self._close_size_box)
        editor.show()
        editor.selectAll()
        editor.setFocus()
        self._hint("Type the " + WHAT.get(box.kind, "size") + " and press Enter")

    def _close_size_box(self):
        if self._size_edit is None:
            return
        editor = self._size_edit[0]
        self._size_edit = None
        editor.hide()
        editor.deleteLater()

    def _apply_size_box(self):
        if self._size_edit is None:
            return
        editor, box, bid = self._size_edit
        try:
            if box.kind.startswith("roof_"):  # one of the selected roof's sizes (ui/roofobject.py)
                self._apply_roof_box(box, bid, editor.text())
            else:
                value = cad.parse_length(editor.text())
                if value <= 0:
                    raise ValueError("The size must be more than 0.")
                if box.kind == "height":
                    if hasattr(self, "_overlap_clamp_height"):
                        clamped, blocker = self._overlap_clamp_height(bid, value)
                        if blocker is not None and clamped < value - 1e-4:
                            raise ValueError(overlap.stopped_msg(blocker))
                    self.project.set_building_height(bid, value)
                else:
                    base = self.project.item_pose([int(bid)], [], holes=False)
                    self.project.set_wall_length(bid, box.side, value)
                    hidden = self._overlap_hidden() if hasattr(self, "_overlap_hidden") else None
                    ok, _dz, ref = overlap.check_new_items(self.project, [int(bid)], [], allow_stack=False,
                                                           hidden=hidden, base=base)
                    if not ok:
                        if self.project.undo():
                            self.project._redo.pop()
                        raise ValueError(overlap.stopped_msg(ref))
        except ValueError as exc:  # stays open to put right
            self._hint(str(exc))
            editor.selectAll()
            return
        self._close_size_box()
        self._after_model_change(select=[bid])
