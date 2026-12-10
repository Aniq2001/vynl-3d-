"""The Designs panel edits the stairs (ladder, tree, balcony ...) that is selected.

Select a placed design with the Designs panel open and the panel shows that copy's sizes: its Climb, Steps,
Riser, Step height, Scale and the rest, as they were when it went in. Change them, then **Apply to the selected**
(or Enter in a size box): the copy is drawn again at them in one undo step, its paint kept (design_sizes.resize).
**All N copies** changes every copy of its component; otherwise only this copy changes (it gets a component of its
own). The Scale is the copy's own: it changes only the selected copy, its foot staying where it is.

While a design is being placed the panel is for the next one, as before: the bar shows again once something placed
is selected. The tray calls :func:`follow_selection` when the selection, the tool or the model changes."""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt

from .. import design_sizes as dz
from .. import designs as ds


class EditBar(QtWidgets.QFrame):
    """Under the Designs panel's sizes: what is being edited, All N copies, Apply to the selected, Back."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("DesignEditBar")
        self.info = None  # the selected copy (design_sizes.Sized)
        self.scale_ok = False  # does the panel's Scale stand for this copy's (scaled evenly, within its range)?
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 4, 0, 4)
        lay.setSpacing(4)
        self.label = QtWidgets.QLabel()
        self.label.setObjectName("DesignEditLabel")
        self.label.setWordWrap(True)
        f = self.label.font()
        f.setBold(True)
        self.label.setFont(f)
        lay.addWidget(self.label)
        self.note = QtWidgets.QLabel()
        self.note.setObjectName("DesignEditNote")
        self.note.setWordWrap(True)
        self.note.setProperty("muted", True)
        lay.addWidget(self.note)
        self.every = QtWidgets.QCheckBox()
        self.every.setObjectName("DesignEditEvery")
        self.every.setToolTip("Tick: every copy of this component takes the new sizes (each keeps its own Scale). "
                              "Untick: only the selected copy, as a component of its own")
        lay.addWidget(self.every)
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(6)
        self.apply_btn = QtWidgets.QPushButton("Apply to the selected")
        self.apply_btn.setObjectName("DesignEditApply")
        self.apply_btn.setCursor(Qt.PointingHandCursor)
        self.apply_btn.setToolTip("Draw the selected copy again at the sizes above (Enter in a size box does it "
                                  "too) · one undo step")
        self.back_btn = QtWidgets.QPushButton("Back to its sizes")
        self.back_btn.setObjectName("DesignEditBack")
        self.back_btn.setToolTip("Show the selected copy's own sizes again (what was typed is dropped)")
        row.addWidget(self.apply_btn)
        row.addWidget(self.back_btn)
        row.addStretch(1)
        lay.addLayout(row)
        self.hide()


def _bar(win):
    """The panel's edit bar, made the first time (under the sizes, above Real textures)."""
    panel = getattr(win, "designs_panel", None)
    if panel is None:
        return None
    bar = getattr(panel, "edit_bar", None)
    if bar is None:
        bar = panel.edit_bar = EditBar(panel)
        lay = panel.layout()
        lay.insertWidget(lay.indexOf(panel.form_box) + 1, bar)
        bar.apply_btn.clicked.connect(lambda: apply(win))
        bar.back_btn.clicked.connect(lambda: load(win, force=True))
        panel.sizes_changed.connect(lambda: update(win))
        panel.selected.connect(lambda *_: (_enter_applies(win), update(win)))
        panel.chosen.connect(lambda *_: stop(win))  # a tile clicked: the panel is for placing a new one
        panel.community_opened.connect(lambda *_: update(win))
    return bar


def _enter_applies(win):
    """The panel made its size boxes again: Enter in one applies to the selected copy, as in Entity Info (only
    while one is being edited; placing, Enter just takes the size)."""
    for box in win.designs_panel.boxes.values():
        box.lineEdit().returnPressed.connect(lambda: QtCore.QTimer.singleShot(0, lambda: apply(win, enter=True)))


def selected_copy(win):
    """The one placed design copy selected that can take new sizes (design_sizes.sized_copy), or None."""
    one = getattr(win, "_single_group", None)
    g = one() if one is not None else None
    return dz.sized_copy(win.project, g.id) if g is not None else None


def placing(win) -> bool:
    return getattr(win, "click_mode", "") in ("design", "preset")


def follow_selection(win):
    """The selection, the tool or the model changed while the Designs panel is open: edit the selected copy, or
    go back to placing."""
    bar = _bar(win)
    if bar is None:
        return
    info = None if placing(win) else selected_copy(win)
    if info is None:
        stop(win)
        return
    load(win, info)


def load(win, info=None, force: bool = False):
    """Show the selected copy's sizes and Scale in the panel and the bar under them."""
    bar, panel = _bar(win), win.designs_panel
    info = info if info is not None else selected_copy(win)
    if info is None:
        stop(win)
        return
    d = info.design
    same = (not force and bar.info is not None and bar.info.gid == info.gid and panel.key == d.key
            and ds.values_text(bar.info.own) == ds.values_text(info.own)
            and abs(bar.info.scale - info.scale) < 1e-9)
    bar.info = info
    if not same:
        kept = panel._sizes.get(d.key, {})
        panel._sizes[d.key] = dict(info.own, _turn=kept.get("_turn", 0.0), _scale=info.scale)
        panel.select(d.key)  # its sizes in the boxes (the panel's own path: Scale, Step height, notes ...)
    lo, hi = ds.scale_range(d.key, panel.values())
    bar.scale_ok = info.even and lo - 1e-9 <= info.scale <= hi + 1e-9
    bar.every.setText(f"All {info.copies} copies")
    bar.every.setVisible(info.copies > 1)
    bar.every.setChecked(False)
    bar.show()
    update(win)


def stop(win):
    """Nothing to edit (nothing placed selected, or a design being placed): the panel is for placing again."""
    bar = getattr(getattr(win, "designs_panel", None), "edit_bar", None)
    if bar is not None:
        bar.info = None
        bar.hide()


def changed(win) -> bool:
    """Do the panel's sizes or Scale differ from the selected copy's?"""
    bar, panel = win.designs_panel.edit_bar, win.designs_panel
    info = bar.info
    if info is None or panel.key != info.design.key:
        return False
    if ds.values_text(info.design.values(panel.values())) != ds.values_text(info.own):
        return True
    return bar.scale_ok and abs(panel.scale() - info.scale) > 0.005


def update(win):
    """The bar follows the panel: what it would change, Apply only when something did."""
    panel = getattr(win, "designs_panel", None)
    bar = getattr(panel, "edit_bar", None)
    if bar is None or bar.info is None:
        return
    info = bar.info
    from .designs_panel import COMMUNITY

    if panel.key != info.design.key or panel.kind == COMMUNITY:  # another design on show (a kind, a search)
        bar.hide()
        return
    bar.show()
    d = info.design
    now = (dz.summary(d.key, info.own, info.scale) if d.key in ds.LINKED else "")
    bar.label.setText(f"Editing the selected {d.name.lower()}" + (f" · now {now}" if now else ""))
    if not info.even:
        tip = "It is stretched, so the Scale here leaves it as it is."
    elif not bar.scale_ok:
        tip = f"It is drawn at {info.scale * 100:.0f} %: the Scale here leaves it as it is."
    else:
        tip = "The Scale is this copy's own."
    bar.note.setText("Change its sizes, Step height or Scale above, then Apply (or press Enter in a box). " + tip
                     + " Click a tile to place a new one instead.")
    bar.apply_btn.setEnabled(changed(win))
    bar.back_btn.setEnabled(changed(win))


def apply(win, enter: bool = False) -> bool:
    """Apply to the selected: the copy takes the panel's sizes (and Scale) in one undo step, still selected."""
    from .sizes_editor import apply_sizes

    panel = win.designs_panel
    bar = getattr(panel, "edit_bar", None)
    if bar is None or bar.info is None or bar.isHidden() or not changed(win):
        return False
    info = bar.info
    scale = panel.scale() if bar.scale_ok and abs(panel.scale() - info.scale) > 0.005 else None
    return apply_sizes(win, info.gid, panel.values(), bar.every.isChecked() and bar.every.isVisible(),
                       scale=scale, own=True)
