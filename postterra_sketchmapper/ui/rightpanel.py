"""The right-hand panel: Scene tree and combined Stickers workflow on top, and below them the sections for what is
selected or active."""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt

from . import motion
from .widgets import Segmented

DRAWING_MODES = {"rect", "poly", "circle", "ngon", "pushpull", "movebld", "rotatebld", "scalebld", "curve", "shape"}  # tools that use Snap / New height
SECTION_ORDER = ("sticker", "roof", "building", "drawing", "sun")
PAGES = ("scene", "stickers")


def visible_sections(sticker_selected: bool, buildings_selected: int, mode: str, sun_open: bool,
                     roof_selected: bool = False) -> list[str]:
    """Which sections to show under the Scene / Stickers view, top to bottom."""
    on = {"sticker": bool(sticker_selected), "roof": bool(roof_selected),
          "building": buildings_selected > 0 and not roof_selected,
          "drawing": mode in DRAWING_MODES, "sun": bool(sun_open)}
    return [k for k in SECTION_ORDER if on[k]]


class RightPanel(QtWidgets.QWidget):
    """Scene tree (and optional Stickers workflow page) on top, with the shown contextual sections underneath; they
    scroll when too tall."""

    pageChanged = QtCore.Signal(str)  # "scene" or "stickers"
    outlineToggled = QtCore.Signal(bool)

    def __init__(self, tree_box: QtWidgets.QWidget, sections: dict, parent=None,
                 sticker_workflow: QtWidgets.QWidget | None = None,
                 show_outlines: bool = True):
        super().__init__(parent)
        self.setObjectName("RightPanel")
        self.sections = dict(sections)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.mode_switch: Segmented | None = None
        self._top_stack: QtWidgets.QStackedWidget | None = None
        self._sticker_scroll: QtWidgets.QScrollArea | None = None

        bar = QtWidgets.QWidget()
        bar.setObjectName("RightPanelTopBar")
        bl = QtWidgets.QHBoxLayout(bar)
        bl.setContentsMargins(8, 6, 8, 4)
        bl.setSpacing(8)
        self.outline_check = QtWidgets.QCheckBox("Outline")
        self.outline_check.setObjectName("SceneOutlineCheck")
        self.outline_check.setCursor(Qt.PointingHandCursor)
        self.outline_check.setChecked(bool(show_outlines))
        self.outline_check.setToolTip("Show or hide model and building outlines (Shift+O)")
        self.outline_check.toggled.connect(self.outlineToggled.emit)
        self.outline_checkbox = self.outline_check
        bl.addWidget(self.outline_check, 0, Qt.AlignVCenter)
        self._top_bar = bar

        if sticker_workflow is not None:
            self.mode_switch = Segmented(["Scene", "Stickers"])
            self.mode_switch.setToolTip("Switch between the Scene tree and the Sticker library / placement workflow")
            self.mode_switch.changed.connect(self._switch_clicked)
            bl.addWidget(self.mode_switch, 1, Qt.AlignRight | Qt.AlignVCenter)
            lay.addWidget(bar)

            self._sticker_scroll = QtWidgets.QScrollArea()
            self._sticker_scroll.setObjectName("StickerWorkflowScroll")
            self._sticker_scroll.setWidgetResizable(True)
            self._sticker_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
            self._sticker_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            self._sticker_scroll.verticalScrollBar().setSingleStep(16)
            self._sticker_scroll.setWidget(sticker_workflow)

            self._top_stack = QtWidgets.QStackedWidget()
            self._top_stack.addWidget(tree_box)
            self._top_stack.addWidget(self._sticker_scroll)
            lay.addWidget(self._top_stack, 1)
        else:
            bl.addStretch(1)
            lay.addWidget(bar)
            lay.addWidget(tree_box, 1)
        self._inner = QtWidgets.QWidget()
        iv = QtWidgets.QVBoxLayout(self._inner)
        iv.setContentsMargins(6, 4, 6, 6)
        iv.setSpacing(6)
        for key in SECTION_ORDER:
            if key in self.sections:
                iv.addWidget(self.sections[key])
                self.sections[key].hide()
        self._scroll = QtWidgets.QScrollArea()
        self._scroll.setObjectName("RightSections")
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._scroll.setWidget(self._inner)
        self._scroll.hide()
        lay.addWidget(self._scroll)
        self._shown: list[str] = []

    def active_page(self) -> str:
        """Which top page is active: 'scene' or 'stickers'."""
        if self._top_stack is None:
            return "scene"
        idx = self._top_stack.currentIndex()
        return PAGES[idx] if 0 <= idx < len(PAGES) else "scene"

    def set_page(self, name: str, *, emit: bool = False) -> None:
        """Switch between 'scene' and 'stickers' when the Stickers workflow is hosted in this panel."""
        if self._top_stack is None or name not in PAGES:
            return
        idx = PAGES.index(name)
        changed = self._top_stack.currentIndex() != idx
        self._top_stack.setCurrentIndex(idx)
        if self.mode_switch is not None and self.mode_switch.index() != idx:
            self.mode_switch.set_index(idx)
        if changed:
            self._fit()
            cur = self._top_stack.currentWidget()
            if cur is not None and self.isVisible():
                motion.fade_in(cur, rise=6)
            if emit:
                self.pageChanged.emit(name)

    def _switch_clicked(self, idx: int) -> None:
        if self._top_stack is None or not (0 <= idx < len(PAGES)):
            return
        name = PAGES[idx]
        changed = self._top_stack.currentIndex() != idx
        self._top_stack.setCurrentIndex(idx)
        self._fit()
        if changed:
            cur = self._top_stack.currentWidget()
            if cur is not None and self.isVisible():
                motion.fade_in(cur, rise=6)
        self.pageChanged.emit(name)

    def show_sections(self, names) -> None:
        names = [n for n in names if n in self.sections]
        before = set(self._shown)
        for key, w in self.sections.items():
            w.setVisible(key in names)
        self._shown = names
        self._scroll.setVisible(bool(names))
        QtCore.QTimer.singleShot(0, self, self._fit)
        self._fit()
        for key in names:
            if key not in before:  # a section that just appeared fades in
                motion.fade_in(self.sections[key], rise=6)

    def shown(self) -> list[str]:
        return list(self._shown)

    def _fit(self) -> None:
        """Give the sections the height they need, leaving room for the Scene tree or Stickers workflow above."""
        if not self._shown:
            return
        self._inner.adjustSize()
        need = self._inner.sizeHint().height() + 2
        share = 0.55 if self.active_page() == "stickers" else (2 / 3)
        room = int(self.height() * share) if self.height() > 0 else need
        self._scroll.setFixedHeight(max(60, min(need, room)))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._fit()
