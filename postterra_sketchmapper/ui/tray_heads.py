"""The parts that give the Tags and Materials panels SketchUp's look (used by ui/default_tray.py on the panels' own
pages, so the panel tray and the Default Tray show the same panel):

* Tags: an eye in front of each tag's name (click it to show or hide the tag) instead of a tick box, and a Dashes
  column ("Default": SketchMapper's tags have no dash patterns yet).
* Materials: the library box's choices (MATERIAL_LIBRARIES) and the Back / Forward history of what was chosen.
"""
from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

# the Materials panel's library box: name -> (the app's own materials in it (None: every one), the word searched in
# the free ambientCG materials (None: no search))
MATERIAL_LIBRARIES = {
    "In this app": (None, None),
    "Brick": (("Brick",), "brick"),
    "Stone": ((), "stone"),
    "Concrete": (("Concrete",), "concrete"),
    "Wood": ((), "wood"),
    "Tiles": ((), "tiles"),
    "Roofing": (("Roof tiles",), "roofing"),
    "Glass": (("Glass curtain wall", "Facade windows"), "glass"),
    "Metal": ((), "metal"),
    "Ground": ((), "ground"),
    "Map pictures": ("map", None),  # the map materials (Satellite photo, Street map)
}
HOME_LIBRARY = "In this app"
EYE = 18  # px: the eye in front of a tag's name


def _checked(index) -> bool:
    value = index.data(Qt.CheckStateRole)
    try:
        return Qt.CheckState(value) == Qt.Checked
    except (TypeError, ValueError):
        return value == 2


class TagEyeDelegate(QtWidgets.QStyledItemDelegate):
    """The tag list's first column: an eye (shown) or a crossed eye (hidden) in place of the tick box; a click on it
    shows or hides the tag (it changes the row's tick, so the window's own code does the rest)."""

    def __init__(self, parent, icons):
        super().__init__(parent)
        self._icons = icons  # () -> (eye, crossed eye) QIcons in the theme's colours

    @staticmethod
    def toggle(item: QtWidgets.QTreeWidgetItem) -> None:
        """Show or hide the tag of this row (as a click on its eye)."""
        item.setCheckState(0, Qt.Unchecked if item.checkState(0) == Qt.Checked else Qt.Checked)

    @staticmethod
    def eye_rect(rect: QtCore.QRect) -> QtCore.QRect:
        return QtCore.QRect(rect.left() + 3, rect.top() + (rect.height() - EYE) // 2, EYE, EYE)

    def initStyleOption(self, option, index):
        super().initStyleOption(option, index)
        option.features &= ~QtWidgets.QStyleOptionViewItem.HasCheckIndicator

    def paint(self, painter, option, index):
        opt = QtWidgets.QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        widget = opt.widget
        style = widget.style() if widget is not None else QtWidgets.QApplication.style()
        style.drawPrimitive(QtWidgets.QStyle.PE_PanelItemViewItem, opt, painter, widget)
        opt.rect = option.rect.adjusted(EYE + 8, 0, 0, 0)
        style.drawControl(QtWidgets.QStyle.CE_ItemViewItem, opt, painter, widget)
        eye, crossed = self._icons()
        (eye if _checked(index) else crossed).paint(painter, self.eye_rect(option.rect))

    def sizeHint(self, option, index):
        s = super().sizeHint(option, index)
        return QtCore.QSize(s.width() + EYE + 8, max(s.height(), EYE + 4))

    def editorEvent(self, event, model, option, index):
        kind = event.type()
        if kind in (QtCore.QEvent.MouseButtonPress, QtCore.QEvent.MouseButtonRelease,
                    QtCore.QEvent.MouseButtonDblClick):
            if self.eye_rect(option.rect).contains(event.position().toPoint()):
                if kind == QtCore.QEvent.MouseButtonRelease and event.button() == Qt.LeftButton:
                    model.setData(index, Qt.Unchecked if _checked(index) else Qt.Checked, Qt.CheckStateRole)
                return True  # the eye takes the click: no rename on a double-click there
        return False


class DashesDelegate(QtWidgets.QStyledItemDelegate):
    """The tag list's Dashes column: every tag draws its edges as solid lines ("Default")."""

    def initStyleOption(self, option, index):
        super().initStyleOption(option, index)
        if not option.text:
            option.text = "Default"

    def sizeHint(self, option, index):  # the column sizes to "Default", not to an empty cell
        size = super().sizeHint(option, index)
        return QtCore.QSize(max(size.width(), option.fontMetrics.horizontalAdvance("Default") + 16), size.height())


class LibraryHistory:
    """Back and Forward through the libraries chosen in the Materials panel, as a browser's."""

    def __init__(self, first: str):
        self._items = [first]
        self._at = 0

    def visit(self, name: str) -> None:
        if name == self._items[self._at]:
            return
        del self._items[self._at + 1:]
        self._items.append(name)
        self._at += 1

    def back(self) -> str | None:
        if self._at == 0:
            return None
        self._at -= 1
        return self._items[self._at]

    def forward(self) -> str | None:
        if self._at >= len(self._items) - 1:
            return None
        self._at += 1
        return self._items[self._at]

    def can_go(self) -> tuple[bool, bool]:
        return self._at > 0, self._at < len(self._items) - 1


def layout_widgets(item) -> list:
    """Every widget in a layout item (a widget, or a layout and the layouts in it)."""
    w = item.widget()
    if w is not None:
        return [w]
    lay = item.layout()
    if lay is None:
        return []
    out = []
    for i in range(lay.count()):
        out += layout_widgets(lay.itemAt(i))
    return out
