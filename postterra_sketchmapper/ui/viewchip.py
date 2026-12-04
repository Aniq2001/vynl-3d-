"""The 3D view's hint chip: what the active tool wants next, or what is selected, on a small pill of frosted glass in
the view's lower-left corner.

A long hint wraps onto more lines instead of running off the view, and keeps clear of the axes in the lower-right
corner. When the hint changes the chip glides to its new size, the text already on its final lines (the glass opens
up over it rather than the words re-wrapping as it grows); clicks go straight through it to the view. The window gives
it real glass with :class:`~.glass.GlassBackdrop`, reading :meth:`ViewChip.slot` behind it.
"""
from __future__ import annotations

import math

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from . import motion

MARGIN = 12  # from the view's edges
PAD_X, PAD_Y = 12, 6  # inside the glass


class ViewChip(QtWidgets.QLabel):
    def __init__(self, host: QtWidgets.QWidget):
        super().__init__(host)
        self.setObjectName("ViewChip")
        self.setWordWrap(True)
        self.setTextFormat(Qt.PlainText)
        self.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.setContentsMargins(PAD_X, PAD_Y, PAD_X, PAD_Y)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self._area = QtCore.QRect(0, 0, host.width(), host.height())
        self._reserve = 0
        self.hide()

    # ------------------------------------------------------------------ where it goes
    def set_area(self, area: QtCore.QRect, reserve_right: int = 0) -> None:
        """The part of the host the chip sits in (the 3D view), and how much of its right side to keep free."""
        area, reserve = QtCore.QRect(area), max(0, int(reserve_right))
        if area == self._area and reserve == self._reserve:
            return
        self._area, self._reserve = area, reserve
        if self.text():
            motion.stop(self, b"geometry")
            self.setGeometry(self.target_geometry())

    def max_width(self) -> int:
        return max(120, self._area.width() - 2 * MARGIN - self._reserve)

    def _layout(self) -> tuple[QtCore.QSize, bool]:
        """The text's size on its final lines, and whether it wraps. Measured with exact (fractional) widths, as the
        text is drawn: whole-pixel widths can come out a pixel short at 125 % scaling and wrap the last word."""
        self.ensurePolished()
        fm = QtGui.QFontMetricsF(self.font())
        inner = self.max_width() - 2 * PAD_X
        text = self.text()
        one = fm.horizontalAdvance(text)
        if one + 2 <= inner:
            return QtCore.QSize(math.ceil(one) + 2, math.ceil(fm.height())), False
        box = fm.boundingRect(QtCore.QRectF(0, 0, inner, 100000), Qt.TextWordWrap, text)
        return QtCore.QSize(min(inner, math.ceil(box.width()) + 2), math.ceil(box.height())), True

    def target_geometry(self) -> QtCore.QRect:
        """Where the chip ends up for its current text: as wide as the text needs, wrapped to fit the view."""
        size, _wraps = self._layout()
        w, h = size.width() + 2 * PAD_X, size.height() + 2 * PAD_Y
        return QtCore.QRect(self._area.left() + MARGIN, self._area.bottom() - MARGIN - h + 1, w, h)

    def text_rect(self) -> QtCore.QRect:
        """Where the text is drawn in the chip: at its final size, from the left padding, centred top to bottom (so
        while the chip glides the glass reveals the text instead of squeezing it)."""
        size, _wraps = self._layout()
        return QtCore.QRect(PAD_X, (self.height() - size.height()) // 2, size.width(), size.height())

    def paintEvent(self, _e):
        if not self.text():
            return
        _size, wraps = self._layout()
        p = QtGui.QPainter(self)
        try:
            p.setFont(self.font())
            p.setPen(self.palette().color(QtGui.QPalette.WindowText))
            p.setClipRect(self.rect())
            p.drawText(self.text_rect(), Qt.AlignLeft | Qt.AlignVCenter | (Qt.TextWordWrap if wraps else 0),
                       self.text())
        finally:
            p.end()

    def changeEvent(self, e):
        super().changeEvent(e)
        if e.type() in (QtCore.QEvent.FontChange, QtCore.QEvent.StyleChange) and self.isVisible() and self.text():
            motion.stop(self, b"geometry")  # a new theme or font: the text needs another size
            self.setGeometry(self.target_geometry())

    def slot(self) -> QtCore.QRect:
        """The strip along the bottom of the view that the chip is in or is gliding to (for the glass to read)."""
        top = min(self.geometry().top(), self.target_geometry().top()) - MARGIN
        top = max(self._area.top(), top)
        return QtCore.QRect(self._area.left(), top, self._area.width(), self._area.bottom() - top + 1)

    # ------------------------------------------------------------------ what it says
    def show_text(self, text: str) -> None:
        """Show *text* (hide the chip when it is empty). A chip already showing glides to its new size."""
        text = (text or "").strip()
        if not text:
            self.setText("")
            self.hide()
            return
        if text == self.text() and self.isVisible():
            return
        was_showing = self.isVisible() and bool(self.text())
        self.setText(text)
        target = self.target_geometry()
        if was_showing:
            motion.animate(self, b"geometry", target, ms=380)
        else:
            self.setGeometry(target)
            self.show()
            self.raise_()
            motion.fade_in(self, ms=220)
