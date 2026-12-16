"""The parts that give the Tags and Materials panels SketchUp's look (used by ui/default_tray.py on the panels' own
pages, so the panel tray and the Default Tray show the same panel):

* Tags: an eye in front of each tag's (or tag folder's) name (click it to show or hide it) instead of a tick box,
  and an editable Dashes column with line-style previews (Default, Dashed, Dotted, Dash-Dot, Long Dash).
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
FOLDER_ROLE = Qt.UserRole + 7  # folder name (str) on tag-folder rows in layer_tree; None on tag rows

DASH_PATTERNS = ("Default", "Dashed", "Dotted", "Dash-Dot", "Long Dash")
DASH_VTK_STIPPLE = {
    "Default": 0xFFFF,
    "Dashed": 0x00FF,
    "Dotted": 0x1111,
    "Dash-Dot": 0x1C47,
    "Long Dash": 0x0FFF,
}
_DASH_PREVIEW_W = 20  # px: subtle horizontal line preview before the dash label


def _is_folder_row(index) -> bool:
    if not index.isValid():
        return False
    sib = index.siblingAtColumn(0) if index.column() != 0 else index
    return bool(sib.data(FOLDER_ROLE))


def _dash_pen(pattern: str, color: QtGui.QColor) -> QtGui.QPen:
    pen = QtGui.QPen(color, 1.3)
    if pattern == "Dashed":
        pen.setStyle(Qt.DashLine)
    elif pattern == "Dotted":
        pen.setStyle(Qt.DotLine)
    elif pattern == "Dash-Dot":
        pen.setStyle(Qt.DashDotLine)
    elif pattern == "Long Dash":
        pen.setStyle(Qt.CustomDashLine)
        pen.setDashPattern([7.0, 3.0])
    else:
        pen.setStyle(Qt.SolidLine)
    return pen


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

    def createEditor(self, parent, option, index):
        if index.data(Qt.UserRole) == "0":
            return None  # layer "0" keeps its name (even when its Dashes column is editable)
        return super().createEditor(parent, option, index)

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
    """The tag list's Dashes column: renders a subtle line-style preview + pattern label, and opens a combo box
    editor to switch a tag's dash pattern (Default, Dashed, Dotted, Dash-Dot, Long Dash)."""

    def initStyleOption(self, option, index):
        super().initStyleOption(option, index)
        if _is_folder_row(index):
            option.text = ""
        elif not option.text:
            option.text = "Default"

    def paint(self, painter, option, index):
        opt = QtWidgets.QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        widget = opt.widget
        style = widget.style() if widget is not None else QtWidgets.QApplication.style()
        style.drawPrimitive(QtWidgets.QStyle.PE_PanelItemViewItem, opt, painter, widget)
        if _is_folder_row(index):
            return
        pattern = opt.text if opt.text in DASH_PATTERNS else "Default"
        color = opt.palette.color(
            QtGui.QPalette.HighlightedText if (opt.state & QtWidgets.QStyle.State_Selected) else QtGui.QPalette.Text
        )
        # Subtle line-style preview on the left of the cell
        line_x1 = opt.rect.left() + 5
        line_x2 = line_x1 + _DASH_PREVIEW_W
        mid_y = opt.rect.center().y()
        painter.save()
        preview_color = QtGui.QColor(color)
        preview_color.setAlpha(185)
        painter.setPen(_dash_pen(pattern, preview_color))
        painter.drawLine(line_x1, mid_y, line_x2, mid_y)
        painter.restore()
        # Pattern name to the right of the preview
        text_rect = opt.rect.adjusted(_DASH_PREVIEW_W + 10, 0, -4, 0)
        painter.save()
        painter.setPen(color)
        painter.setFont(opt.font)
        elided = opt.fontMetrics.elidedText(pattern, Qt.ElideRight, max(text_rect.width(), 0))
        painter.drawText(text_rect, Qt.AlignVCenter | Qt.AlignLeft, elided)
        painter.restore()

    def sizeHint(self, option, index):  # room for line preview + pattern label, never cut to "Defa…"
        size = super().sizeHint(option, index)
        label = str(index.data(Qt.DisplayRole) or "Default") if not _is_folder_row(index) else "Default"
        w = max(option.fontMetrics.horizontalAdvance("Default"), option.fontMetrics.horizontalAdvance(label))
        return QtCore.QSize(max(size.width(), w + _DASH_PREVIEW_W + 20), max(size.height(), EYE + 4))

    def createEditor(self, parent, option, index):
        if _is_folder_row(index):
            return None
        combo = QtWidgets.QComboBox(parent)
        combo.addItems(list(DASH_PATTERNS))
        combo.activated.connect(lambda *_: (self.commitData.emit(combo), self.closeEditor.emit(combo)))
        return combo

    def setEditorData(self, editor, index):
        if not isinstance(editor, QtWidgets.QComboBox):
            return
        val = str(index.data(Qt.EditRole) or index.data(Qt.DisplayRole) or "Default")
        idx = editor.findText(val)
        editor.setCurrentIndex(idx if idx >= 0 else 0)

    def setModelData(self, editor, model, index):
        if not isinstance(editor, QtWidgets.QComboBox):
            return
        model.setData(index, editor.currentText(), Qt.EditRole)

    def updateEditorGeometry(self, editor, option, index):
        editor.setGeometry(option.rect)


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
