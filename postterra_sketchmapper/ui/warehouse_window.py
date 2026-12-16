"""The 3D Warehouse window (File › 3D Warehouse…, View › 3D Warehouse…, the tray's 3D Warehouse panel, and the
Components panel's Get models… button): browse ready-made models and place them in the design.

* WarehouseBrowser: search bar, filter chips (All, Favorites, Recent, Ground, Wall, Facade, Roofs),
  model cards with favourite stars, and smooth pixel scrolling. The tray panel uses the compact version
  where a single click places the model.
* WarehouseWindow: sidebar of places on the left, gallery / Community / SketchUp pages in the middle,
  and a details pane on the right with drag-to-orbit 3D preview and scale presets.

The window stays free of warehouse I/O: *host* (ui/warehousetools.py WarehouseTools) supplies ``warehouse``,
``_wh_picture(item, done(pixmap))`` and placement actions."""
from __future__ import annotations

import time

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import warehouse as wh
from . import motion
from . import warehouse_pro as wp

PAGE = 60  # tiles shown per batch (Load more, or scrolling near the bottom, appends the next batch)
TYPING_MS = 180  # debounce after keystrokes before running search
REVEAL_MS = 160  # fade-in duration when an async thumbnail arrives
HOVER_MS = 130  # card hover lift & border transition duration

_ROLE_BADGE = Qt.UserRole + 2  # right-aligned sidebar count pill (keeps item.text() exact)
_ROLE_HEADER = Qt.UserRole + 3  # True on non-selectable sidebar headings (e.g. "Sarawak")
_ROLE_INDENT = Qt.UserRole + 4  # True on indented Sarawak sub-kinds
_ROLE_PLACE = Qt.UserRole + 5  # short placement label ("Ground", "Wall cut", "Facade", "Roof")

PLACES = (  # source, label, tip
    (None, "All models", "Search everything at once"),
    ("polyhaven", "Free models (Poly Haven)", "About 500 free CC0 models: furniture, plants, lights, props, rocks"),
    ("mine", "My warehouse", "What you saved with Save to My warehouse"),
    ("files", "Downloaded", "Model files you brought in or downloaded from SketchUp's 3D Warehouse"),
    ("folder", "Model library", "Model files in your Model library folder"),
    ("designs", "Designs", "The app's own doors, windows, stairs, ready buildings, roofs and more"),
)
SKETCHUP_PAGE = "sketchup"
COMMUNITY_PAGE = "community"
KIND = "designs:"  # sidebar entry showing one Designs kind: "designs:Church", "designs:Longhouse"

BADGE = {"polyhaven": "Poly Haven", "mine": "Mine", "files": "Downloaded", "folder": "Library", "designs": "Design"}
_PLACEHOLDERS: dict = {}


def kind_places() -> list:
    """(source, label, tip, indented) of the Design kinds shown directly in the sidebar."""
    from .. import design_sarawak as sw
    from .. import designs as ds

    out = [(KIND + "Church", "Church", "Crosses, Gothic windows, buttresses and the other church pieces", False)]
    built = [k for k in sw.KINDS if k in ds.CATEGORIES]
    if built:
        out.append((None, "Sarawak", "Ready-made pieces of Sarawak's buildings", False))
        out += [(KIND + k, k, f"Sarawak's {k} pieces", True) for k in built]
    return out


def _place_label(source) -> str:
    if isinstance(source, str) and source.startswith(KIND):
        return source[len(KIND):]
    return next((label for s, label, _t in PLACES if s == source), "")


def placeholder(item: wh.Item, side: int, dark: bool = False) -> QtGui.QPixmap:
    """Soft placeholder shown while the real thumbnail renders on a background thread."""
    word = item.category if item.source in ("files", "folder") and item.category else BADGE.get(item.source, "")
    key = (word[:12], side, bool(dark))
    pm = _PLACEHOLDERS.get(key)
    if pm is None:
        pm = _PLACEHOLDERS[key] = _draw_placeholder(word[:12], side, dark=bool(dark))
    return pm


def _draw_placeholder(word: str, side: int, dark: bool = False) -> QtGui.QPixmap:
    dpr = 2.0
    pm = QtGui.QPixmap(int(side * dpr), int(side * dpr))
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.transparent)
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    rect = QtCore.QRectF(2.5, 2.5, side - 5.0, side - 5.0)
    grad = QtGui.QLinearGradient(rect.topLeft(), rect.bottomRight())
    if dark:
        grad.setColorAt(0.0, QtGui.QColor(36, 48, 67, 215))
        grad.setColorAt(1.0, QtGui.QColor(26, 36, 52, 215))
        edge, ink = QtGui.QColor(56, 74, 102, 160), QtGui.QColor(138, 158, 186)
    else:
        grad.setColorAt(0.0, QtGui.QColor(226, 232, 240, 175))
        grad.setColorAt(1.0, QtGui.QColor(203, 213, 225, 175))
        edge, ink = QtGui.QColor(148, 163, 184, 110), QtGui.QColor(100, 116, 139)
    p.setPen(QtGui.QPen(edge, 1.0))
    p.setBrush(grad)
    p.drawRoundedRect(rect, side * 0.14, side * 0.14)
    p.setPen(ink)
    f = p.font()
    f.setPixelSize(max(9, side // 8))
    f.setBold(True)
    p.setFont(f)
    p.drawText(rect, Qt.AlignCenter, word)
    p.end()
    return pm


def size_text(item: wh.Item, scale: float = 1.0) -> str:
    if len(item.size_m) >= 3 and max(item.size_m) > 0:
        return " × ".join(f"{s * scale:.2f}".rstrip("0").rstrip(".") for s in item.size_m[:3]) + " m"
    return ""


def _design_of(item: wh.Item):
    if item.source != "designs":
        return None
    from .. import designs as ds

    return ds.BY_KEY.get(item.ident)


def _design_place(item: wh.Item) -> str:
    d = _design_of(item)
    return d.place if d is not None else ""


def _design_scalable(item: wh.Item) -> bool:
    d = _design_of(item)
    if d is None or d.place == "material":
        return False
    from .. import designs as ds

    try:
        lo, hi = ds.scale_range(d.key, {})
    except Exception:
        return True
    return hi > lo


def _ghost_button(label: str, tip: str = "", clicked=None, *, auto_default: bool = True,
                  name: str = "") -> QtWidgets.QPushButton:
    btn = QtWidgets.QPushButton(label)
    if name:
        btn.setObjectName(name)
    btn.setProperty("whGhost", True)
    btn.setAutoDefault(auto_default)
    btn.setCursor(Qt.PointingHandCursor)
    if tip:
        btn.setToolTip(tip)
    if clicked is not None:
        btn.clicked.connect(clicked)
    return btn


def _scale_font(widget: QtWidgets.QWidget, factor: float, *, bold: bool = False) -> None:
    f = widget.font()
    f.setPointSizeF(max(8.0, f.pointSizeF() * factor))
    if bold:
        f.setBold(True)
    widget.setFont(f)


class _AutoHideLabel(QtWidgets.QLabel):
    def setText(self, text: str) -> None:
        super().setText(text)
        self.setVisible(bool(text and text.strip()))


# ------------------------------------------------------------------ smooth wheel scrolling
class SmoothWheelScroller(QtCore.QObject):
    """Smooths discrete mouse-wheel ticks into a gentle 60 fps pixel glide while passing precision trackpad
    pixelDelta scrolls straight through to Qt."""

    def __init__(self, area: QtWidgets.QAbstractScrollArea, step_px: float = 84.0):
        super().__init__(area)
        self._area = area
        self._step_px = float(step_px)
        self._target: float | None = None
        self._pos = 0.0
        self._timer = QtCore.QTimer(self, interval=16, timeout=self._tick)
        self._timer.setTimerType(Qt.PreciseTimer)
        area.viewport().installEventFilter(self)

    def stop(self) -> None:
        self._timer.stop()
        self._target = None

    def is_active(self) -> bool:
        return self._timer.isActive()

    def eventFilter(self, obj, e):
        if e.type() != QtCore.QEvent.Wheel:
            return False
        if e.modifiers() & Qt.ControlModifier:
            return False
        if not e.pixelDelta().isNull():
            self.stop()
            return False
        dy = e.angleDelta().y()
        if not dy:
            return False
        bar = self._area.verticalScrollBar()
        if bar.maximum() <= bar.minimum():
            return False
        if not motion.enabled():
            self.stop()
            step = round(-(dy / 120.0) * self._step_px)
            bar.setValue(max(bar.minimum(), min(bar.maximum(), bar.value() + step)))
            e.accept()
            return True
        if self._target is None or not self._timer.isActive():
            self._pos = float(bar.value())
            self._target = self._pos
        delta = -(dy / 120.0) * self._step_px
        self._target = max(float(bar.minimum()), min(float(bar.maximum()), self._target + delta))
        if not self._timer.isActive():
            self._timer.start()
        e.accept()
        return True

    def _tick(self) -> None:
        if self._target is None:
            self._timer.stop()
            return
        bar = self._area.verticalScrollBar()
        lo, hi = float(bar.minimum()), float(bar.maximum())
        self._target = max(lo, min(hi, self._target))
        diff = self._target - self._pos
        if abs(diff) < 0.75:
            bar.setValue(round(self._target))
            self.stop()
            return
        self._pos += diff * 0.35
        bar.setValue(round(self._pos))


# ------------------------------------------------------------------ animated sidebar list & delegates
class _PlacesList(QtWidgets.QListWidget):
    """Sidebar list with a smoothly gliding active-selection pill and left accent bar."""

    _GLIDE_MS = 175.0

    def __init__(self, get_palette, parent=None):
        super().__init__(parent)
        self._get_palette = get_palette
        self._pill_y: float | None = None
        self._pill_h: float = 32.0
        self._glide: tuple[float, float, float, float, float] | None = None
        self._glide_timer = QtCore.QTimer(self, interval=16, timeout=self._tick_pill)
        self._glide_timer.setTimerType(Qt.PreciseTimer)
        self.currentItemChanged.connect(self._on_current_changed)
        self.verticalScrollBar().valueChanged.connect(self._snap_pill)

    def _target_pill_rect(self, item: QtWidgets.QListWidgetItem | None) -> QtCore.QRectF | None:
        if item is None:
            return None
        r = self.visualItemRect(item)
        if r.isEmpty():
            return None
        return QtCore.QRectF(r).adjusted(4.0, 1.5, -4.0, -1.5)

    def _snap_pill(self) -> None:
        self._glide_timer.stop()
        self._glide = None
        rect = self._target_pill_rect(self.currentItem())
        if rect is None:
            self._pill_y = None
        else:
            self._pill_y, self._pill_h = rect.top(), rect.height()
        self.viewport().update()

    def _on_current_changed(self, cur, _prev) -> None:
        rect = self._target_pill_rect(cur)
        if rect is None:
            self._snap_pill()
            return
        if self._pill_y is None or not motion.enabled() or not self.isVisible():
            self._glide_timer.stop()
            self._glide = None
            self._pill_y, self._pill_h = rect.top(), rect.height()
            self.viewport().update()
            return
        if abs(rect.top() - self._pill_y) < 0.5 and abs(rect.height() - self._pill_h) < 0.5:
            self._snap_pill()
            return
        self._glide = (time.perf_counter(), self._pill_y, self._pill_h, rect.top(), rect.height())
        if not self._glide_timer.isActive():
            self._glide_timer.start()

    def _tick_pill(self) -> None:
        if self._glide is None or not motion.enabled():
            self._snap_pill()
            return
        t0, y0, h0, y1, h1 = self._glide
        t = (time.perf_counter() - t0) * 1000.0 / self._GLIDE_MS
        if t >= 1.0:
            self._pill_y, self._pill_h = y1, h1
            self._glide = None
            self._glide_timer.stop()
        else:
            e = wp.ease_out_cubic(t)
            self._pill_y = y0 + (y1 - y0) * e
            self._pill_h = h0 + (h1 - h0) * e
        self.viewport().update()

    def is_gliding(self) -> bool:
        return self._glide_timer.isActive()

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        if not self._glide_timer.isActive():
            self._snap_pill()

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        cur = self.currentItem()
        if cur is not None:
            rect = self._target_pill_rect(cur)
            if rect is not None:
                if self._pill_y is None or not self._glide_timer.isActive():
                    self._pill_y, self._pill_h = rect.top(), rect.height()
                pill = QtCore.QRectF(rect.left(), self._pill_y, rect.width(), self._pill_h)
                pal = self._get_palette()
                accent = QtGui.QColor(pal.accent)
                p = QtGui.QPainter(self.viewport())
                p.setRenderHint(QtGui.QPainter.Antialiasing)
                p.setBrush(QtGui.QColor(pal.card_selected))
                p.setPen(QtGui.QPen(QtGui.QColor(accent.red(), accent.green(), accent.blue(), 72), 1.0))
                p.drawRoundedRect(pill, 9.0, 9.0)
                bar = QtCore.QRectF(pill.left() + 3.0, pill.top() + 6.0, 3.0, max(8.0, pill.height() - 12.0))
                p.setPen(Qt.NoPen)
                p.setBrush(accent)
                p.drawRoundedRect(bar, 1.5, 1.5)
                p.end()
        super().paintEvent(event)


class _TileDelegate(QtWidgets.QStyledItemDelegate):
    """Paints each model tile as a card with hover lift, placement tag, favourite star, and thumbnail fade-in."""

    def __init__(self, browser: "WarehouseBrowser"):
        super().__init__(browser.list)
        self._browser = browser

    def sizeHint(self, option: QtWidgets.QStyleOptionViewItem, index: QtCore.QModelIndex) -> QtCore.QSize:
        side = self._browser.icon_side
        if self._browser.compact:
            return QtCore.QSize(side + 30, side + 50)
        return QtCore.QSize(self._browser._card_width, side + 70)

    @staticmethod
    def star_rect(item_rect: QtCore.QRect, compact: bool = False) -> QtCore.QRectF:
        pad = 3.0 if compact else 6.0
        card = QtCore.QRectF(item_rect).adjusted(pad, pad, -pad, -pad)
        return QtCore.QRectF(card.right() - 28.0, card.top() + 5.0, 22.0, 22.0)

    def paint(self, painter: QtGui.QPainter, option: QtWidgets.QStyleOptionViewItem, index: QtCore.QModelIndex):
        painter.save()
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)

        compact = self._browser.compact
        pal = self._browser._studio_palette
        rect = QtCore.QRectF(option.rect)
        pad = 3.0 if compact else 5.5
        key = index.data(Qt.UserRole)
        selected = bool(option.state & QtWidgets.QStyle.State_Selected)
        hovered = bool(option.state & QtWidgets.QStyle.State_MouseOver)
        hover_t = 0.0 if compact else self._browser._hover_level(key, hovered)
        lift = -2.8 * hover_t if not selected else (-1.4 - 0.8 * hover_t)

        card = rect.adjusted(pad, pad + lift, -pad, -pad + lift)
        radius = 8.0 if compact else 12.0
        accent = QtGui.QColor(pal.accent)
        ink = QtGui.QColor(pal.ink)

        if not compact:
            base_a = 30 if pal.dark else 13
            hov_a = 24 if pal.dark else 14
            painter.setPen(Qt.NoPen)
            painter.setBrush(QtGui.QColor(0, 0, 0, int(base_a * 0.55 + hover_t * hov_a * 0.55)))
            painter.drawRoundedRect(card.translated(0.0, 3.2 + hover_t * 2.0), radius, radius)
            painter.setBrush(QtGui.QColor(0, 0, 0, int(base_a + hover_t * hov_a)))
            painter.drawRoundedRect(card.translated(0.0, 1.5 + hover_t * 1.0), radius, radius)

        if selected:
            fill = QtGui.QColor(pal.card_selected)
            border = QtGui.QColor(accent)
            pen_w = 1.9
        elif hover_t > 0.01:
            fill = wp.mix_color(QtGui.QColor(pal.card), QtGui.QColor(pal.card_hover), hover_t)
            border = wp.mix_color(QtGui.QColor(pal.border), accent, hover_t * 0.72)
            pen_w = 1.0 + 0.45 * hover_t
        else:
            fill = QtGui.QColor(pal.card)
            border = QtGui.QColor(pal.border)
            pen_w = 1.0

        painter.setBrush(fill)
        painter.setPen(QtGui.QPen(border, pen_w))
        painter.drawRoundedRect(card, radius, radius)

        side = self._browser.icon_side
        top_pad = 5.0 if compact else 10.0
        if not compact:
            stage = QtCore.QRectF(card.left() + 6.0, card.top() + 6.0, card.width() - 12.0, side + 8.0)
            stage_grad = QtGui.QLinearGradient(stage.topLeft(), stage.bottomLeft())
            stage_grad.setColorAt(0.0, QtGui.QColor(pal.stage_top))
            stage_grad.setColorAt(1.0, QtGui.QColor(pal.stage_bot))
            stage_edge = QtGui.QColor(pal.border)
            stage_edge.setAlpha(140)
            painter.setPen(QtGui.QPen(stage_edge, 0.75))
            painter.setBrush(stage_grad)
            painter.drawRoundedRect(stage, 8.0, 8.0)

        icon_rect = QtCore.QRectF(card.center().x() - side / 2.0, card.top() + top_pad, float(side), float(side))
        alpha = self._browser._reveal_alpha(key)
        icon = index.data(Qt.DecorationRole)
        if isinstance(icon, QtGui.QIcon) and not icon.isNull():
            pm = icon.pixmap(QtCore.QSize(side, side))
            if not pm.isNull():
                if alpha < 1.0:
                    it = self._browser._items.get(key)
                    if it is not None:
                        painter.save()
                        painter.setOpacity(1.0 - alpha * 0.85)
                        self._draw_centered_pixmap(painter, icon_rect, placeholder(it, side, dark=pal.dark))
                        painter.restore()
                    painter.save()
                    painter.setOpacity(alpha)
                    self._draw_centered_pixmap(painter, icon_rect, pm)
                    painter.restore()
                else:
                    self._draw_centered_pixmap(painter, icon_rect, pm)

        # Placement tag (top-left, shown on hover or selection)
        if not compact and (selected or hover_t > 0.12):
            place_tag = index.data(_ROLE_PLACE)
            if place_tag:
                painter.save()
                painter.setOpacity(1.0 if selected else hover_t)
                pf = QtGui.QFont(option.font)
                pf.setPointSizeF(max(7.2, pf.pointSizeF() * 0.76))
                pf.setBold(True)
                pw = QtGui.QFontMetricsF(pf).horizontalAdvance(place_tag) + 10.0
                prect = QtCore.QRectF(card.left() + 9.0, card.top() + 9.0, pw, 16.0)
                pill_bg = QtGui.QColor(pal.surface)
                pill_bg.setAlpha(230)
                painter.setBrush(pill_bg)
                painter.setPen(QtGui.QPen(QtGui.QColor(pal.border_strong), 0.8))
                painter.drawRoundedRect(prect, 6.0, 6.0)
                painter.setFont(pf)
                painter.setPen(QtGui.QColor(pal.muted))
                painter.drawText(prect, Qt.AlignCenter, place_tag)
                painter.restore()

        # Favourite star (top-right, always visible when starred)
        if not compact and key:
            starred = self._browser._prefs.is_favorite(key)
            if starred or hover_t > 0.08 or selected:
                srect = self.star_rect(option.rect, compact=False).translated(0.0, lift)
                painter.save()
                painter.setOpacity(1.0 if starred else max(0.38 if selected else 0.0, hover_t * 0.94))
                bg = QtGui.QColor(pal.surface)
                bg.setAlpha(224)
                painter.setBrush(bg)
                painter.setPen(QtGui.QPen(QtGui.QColor(pal.gold if starred else pal.border_strong), 0.9))
                painter.drawEllipse(srect)
                wp.draw_star(painter, srect.center(), 5.8, filled=starred,
                             color=QtGui.QColor(pal.gold if starred else pal.muted))
                painter.restore()

        text = str(index.data(Qt.DisplayRole) or "")
        text_gap = 4.0 if compact else 8.0
        bottom_pad = 4.0 if compact else 7.0
        text_rect = QtCore.QRectF(
            card.left() + 7.0,
            icon_rect.bottom() + text_gap,
            max(10.0, card.width() - 14.0),
            max(20.0, card.bottom() - icon_rect.bottom() - text_gap - bottom_pad),
        )
        font = QtGui.QFont(option.font)
        font.setPointSizeF(max(7.5, font.pointSizeF() * (0.90 if compact else 0.95)))
        if selected:
            font.setBold(True)
        painter.setFont(font)
        painter.setPen(accent if selected else ink)
        painter.drawText(text_rect, Qt.AlignHCenter | Qt.AlignVCenter | Qt.TextWordWrap, text)
        painter.restore()

    @staticmethod
    def _draw_centered_pixmap(painter: QtGui.QPainter, target: QtCore.QRectF, pm: QtGui.QPixmap) -> None:
        dpr = pm.devicePixelRatio() or 1.0
        w, h = pm.width() / dpr, pm.height() / dpr
        if w <= 0 or h <= 0:
            return
        scale = min(1.0, target.width() / w, target.height() / h)
        dw, dh = w * scale, h * scale
        dest = QtCore.QRectF(target.center().x() - dw / 2.0, target.center().y() - dh / 2.0, dw, dh)
        painter.drawPixmap(dest, pm, QtCore.QRectF(0, 0, pm.width(), pm.height()))


class _PlacesDelegate(QtWidgets.QStyledItemDelegate):
    """Paints sidebar rows (dividers, headings, icons, hover highlight, count pills).
    _PlacesList paints the gliding active pill underneath."""

    def __init__(self, parent=None, get_palette=None):
        super().__init__(parent)
        self._get_palette = get_palette

    def sizeHint(self, option: QtWidgets.QStyleOptionViewItem, index: QtCore.QModelIndex) -> QtCore.QSize:
        sz = super().sizeHint(option, index)
        text = str(index.data(Qt.DisplayRole) or "")
        if not text.strip():
            return QtCore.QSize(sz.width(), 12)
        if index.data(_ROLE_HEADER):
            return QtCore.QSize(sz.width(), max(sz.height() + 8, 28))
        return QtCore.QSize(sz.width(), max(sz.height() + 10, 32))

    def paint(self, painter: QtGui.QPainter, option: QtWidgets.QStyleOptionViewItem, index: QtCore.QModelIndex):
        painter.save()
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        rect = QtCore.QRectF(option.rect)
        pal = self._get_palette() if self._get_palette is not None else wp.studio_palette()
        ink = QtGui.QColor(pal.ink)
        muted = QtGui.QColor(pal.muted)
        accent = QtGui.QColor(pal.accent)
        raw_text = str(index.data(Qt.DisplayRole) or "")

        if not raw_text.strip():
            y = rect.center().y()
            painter.setPen(QtGui.QPen(QtGui.QColor(pal.border), 1.0))
            painter.drawLine(QtCore.QPointF(rect.left() + 10.0, y), QtCore.QPointF(rect.right() - 10.0, y))
            painter.restore()
            return

        if index.data(_ROLE_HEADER):
            font = QtGui.QFont(option.font)
            font.setBold(True)
            font.setPointSizeF(max(8.0, font.pointSizeF() * 0.85))
            font.setLetterSpacing(QtGui.QFont.AbsoluteSpacing, 0.7)
            painter.setFont(font)
            painter.setPen(muted)
            painter.drawText(rect.adjusted(12.0, 5.0, -8.0, -1.0), Qt.AlignVCenter | Qt.AlignLeft,
                             raw_text.strip().upper())
            painter.restore()
            return

        selected = bool(option.state & QtWidgets.QStyle.State_Selected)
        hovered = bool(option.state & QtWidgets.QStyle.State_MouseOver)
        pill = rect.adjusted(4.0, 1.5, -4.0, -1.5)
        if hovered and not selected:
            painter.setBrush(QtGui.QColor(pal.card_hover))
            painter.setPen(Qt.NoPen)
            painter.drawRoundedRect(pill, 9.0, 9.0)

        # Right-aligned count pill
        badge = index.data(_ROLE_BADGE)
        right_margin = 10.0
        if badge is not None and badge != "":
            badge_text = str(badge)
            bf = QtGui.QFont(option.font)
            bf.setPointSizeF(max(7.5, bf.pointSizeF() * 0.80))
            bf.setBold(selected)
            bw = max(24.0, QtGui.QFontMetricsF(bf).horizontalAdvance(badge_text) + 11.0)
            bh = min(18.0, pill.height() - 8.0)
            brect = QtCore.QRectF(pill.right() - bw - 7.0, pill.center().y() - bh / 2.0, bw, bh)
            painter.setBrush(QtGui.QColor(accent if selected else pal.pill_bg))
            painter.setPen(Qt.NoPen)
            painter.drawRoundedRect(brect, bh / 2.0, bh / 2.0)
            painter.setFont(bf)
            painter.setPen(QtGui.QColor("#ffffff" if selected else pal.pill_ink))
            painter.drawText(brect, Qt.AlignCenter, badge_text)
            right_margin = bw + 15.0

        indented = bool(index.data(_ROLE_INDENT))
        icon_x = pill.left() + (22.0 if indented else 12.0)
        icon_rect = QtCore.QRectF(icon_x, pill.center().y() - 7.5, 15.0, 15.0)
        wp.draw_place_icon(painter, icon_rect, index.data(Qt.UserRole), ink, accent, selected)

        left_pad = (icon_x - pill.left()) + 21.0
        font = QtGui.QFont(option.font)
        font.setBold(selected)
        painter.setFont(font)
        painter.setPen(accent if selected else ink)
        text_rect = QtCore.QRectF(pill.left() + left_pad, pill.top(),
                                  max(10.0, pill.width() - left_pad - right_margin), pill.height())
        elided = QtGui.QFontMetricsF(font).elidedText(raw_text.strip(), Qt.ElideRight, text_rect.width())
        painter.drawText(text_rect, Qt.AlignVCenter | Qt.AlignLeft, elided)
        painter.restore()


# ------------------------------------------------------------------ browser widget
class WarehouseBrowser(QtWidgets.QWidget):
    """Search bar, filter chips (when full-size), and model tiles. *compact*: the tray's small panel."""

    chosen = QtCore.Signal(object)  # Item to place
    current_changed = QtCore.Signal(object)  # selected Item, or None

    def __init__(self, host, compact: bool = False, parent=None, prefs: wp.WarehousePrefs | None = None):
        super().__init__(parent)
        self.setObjectName("WarehouseBrowserCompact" if compact else "WarehouseBrowser")
        self.host = host
        self.compact = compact
        self.source = None
        self._prefs = prefs if prefs is not None else wp.prefs()
        self._studio_palette = wp.studio_palette(self)
        self._filter_mode = "all"
        self._sort_mode = self._prefs.sort_mode if not compact else "relevant"
        self._found: list = []
        self._shown = 0
        self._items: dict = {}
        self._populating = False
        self._reveals: dict[str, float] = {}
        self._hover_vals: dict[str, float] = {}
        self._hovered_key: str | None = None
        self._last_hover_tick = time.perf_counter()

        self._reveal_timer = QtCore.QTimer(self, interval=16, timeout=self._tick_reveals)
        self._reveal_timer.setTimerType(Qt.PreciseTimer)
        self._hover_timer = QtCore.QTimer(self, interval=16, timeout=self._tick_hover)
        self._hover_timer.setTimerType(Qt.PreciseTimer)

        density_entry = next((d for d in wp.DENSITIES if d[0] == self._prefs.density), wp.DENSITIES[1])
        self.icon_side = 56 if compact else density_entry[2]
        self._min_card_width = (self.icon_side + 34) if compact else density_entry[3]
        self._card_width = self._min_card_width

        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(6 if compact else 8)

        row = QtWidgets.QHBoxLayout()
        row.setSpacing(6)
        self.search_edit = QtWidgets.QLineEdit()
        self.search_edit.setObjectName("WarehouseSearch")
        self.search_edit.setPlaceholderText(
            "Search models…" if compact else "Search 500+ models: mosque, shophouse, door, chair, tree…"
        )
        self.search_edit.setToolTip("Search models (Ctrl+F or / to focus, Esc to clear)")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.returnPressed.connect(lambda: self.search())
        self._typing = QtCore.QTimer(self, singleShot=True, interval=TYPING_MS, timeout=lambda: self.search())
        self.search_edit.textEdited.connect(lambda _t: self._typing.start())
        row.addWidget(self.search_edit, 1)
        self.search_btn = _ghost_button("Search", clicked=lambda: self.search(), auto_default=False)
        row.addWidget(self.search_btn)
        v.addLayout(row)

        # Filter chips (full window only)
        self.filter_bar = QtWidgets.QWidget()
        self.filter_bar.setObjectName("WarehouseFilterBar")
        self.filter_buttons: dict[str, QtWidgets.QPushButton] = {}
        self._filter_group = QtWidgets.QButtonGroup(self)
        self._filter_group.setExclusive(True)
        if not compact:
            fl = QtWidgets.QHBoxLayout(self.filter_bar)
            fl.setContentsMargins(0, 0, 0, 0)
            fl.setSpacing(5)
            for key, label in wp.PLACE_FILTERS:
                btn = QtWidgets.QPushButton(label)
                btn.setProperty("whChip", True)
                btn.setCheckable(True)
                btn.setAutoDefault(False)
                btn.setCursor(Qt.PointingHandCursor)
                if key == "all":
                    btn.setChecked(True)
                btn.clicked.connect(lambda _checked=False, k=key: self.set_filter(k))
                self._filter_group.addButton(btn)
                self.filter_buttons[key] = btn
                fl.addWidget(btn)
            fl.addStretch(1)
            v.addWidget(self.filter_bar)
            self._update_filter_labels()
        else:
            self.filter_bar.setVisible(False)

        self.list = QtWidgets.QListWidget()
        self.list.setObjectName("WarehouseTiles")
        self.list.setViewMode(QtWidgets.QListView.IconMode)
        self.list.setIconSize(QtCore.QSize(self.icon_side, self.icon_side))
        self.list.setResizeMode(QtWidgets.QListView.Adjust)
        self.list.setMovement(QtWidgets.QListView.Static)
        self.list.setWordWrap(True)
        self.list.setUniformItemSizes(True)
        self.list.setVerticalScrollMode(QtWidgets.QAbstractItemView.ScrollPerPixel)
        self.list.setHorizontalScrollMode(QtWidgets.QAbstractItemView.ScrollPerPixel)
        self.list.verticalScrollBar().setSingleStep(20 if compact else 30)
        self.list.setMouseTracking(True)
        self.list.viewport().setMouseTracking(True)
        self.list.viewport().setCursor(Qt.PointingHandCursor)
        self.list.setItemDelegate(_TileDelegate(self))
        self.search_edit.installEventFilter(self)
        self.list.installEventFilter(self)
        self.list.viewport().installEventFilter(self)
        self._scroller = SmoothWheelScroller(self.list, step_px=64.0 if compact else 96.0)
        self.list.setMinimumHeight(170 if compact else 300)
        self._sync_grid_size()
        self.list.currentItemChanged.connect(lambda cur, _prev: self.current_changed.emit(self._item_of(cur)))
        self.list.itemDoubleClicked.connect(lambda it: self._choose(it))
        if compact:
            self.list.itemClicked.connect(lambda it: self._choose(it))
        self.list.verticalScrollBar().valueChanged.connect(self._scrolled)
        v.addWidget(self.list, 1)

        bottom = QtWidgets.QHBoxLayout()
        bottom.setSpacing(6)
        self.status = QtWidgets.QLabel("")
        self.status.setObjectName("WarehouseStatus")
        self.status.setWordWrap(True)
        self.status.setProperty("muted", True)
        bottom.addWidget(self.status, 1)
        self.more_btn = _ghost_button("Load more", clicked=self.show_more, auto_default=False)
        self.more_btn.setVisible(False)
        bottom.addWidget(self.more_btn)
        v.addLayout(bottom)

        self._stale = False
        self._prefs.changed.connect(self._on_prefs_changed)

    def apply_palette(self, pal: wp.StudioPalette) -> None:
        self._studio_palette = pal
        self.list.viewport().update()

    def _on_prefs_changed(self) -> None:
        if not self.compact:
            self._update_filter_labels()
        self.list.viewport().update()

    def _update_filter_labels(self) -> None:
        fav_btn = self.filter_buttons.get("favorites")
        if fav_btn is not None:
            n = self._prefs.favorite_count()
            fav_btn.setText(f"★ Favorites ({n})" if n else "★ Favorites")
        rec_btn = self.filter_buttons.get("recent")
        if rec_btn is not None:
            r = len(self._prefs.recents())
            rec_btn.setText(f"Recent ({r})" if r else "Recent")

    def set_density(self, mode: str) -> None:
        if self.compact:
            return
        entry = next((d for d in wp.DENSITIES if d[0] == mode), None)
        if entry is None:
            return
        self._prefs.set_density(mode)
        self.icon_side = entry[2]
        self._min_card_width = entry[3]
        self.list.setIconSize(QtCore.QSize(self.icon_side, self.icon_side))
        self._sync_grid_size()
        self.list.doItemsLayout()
        self.list.viewport().update()

    def set_sort_mode(self, mode: str) -> None:
        if mode not in wp._SORT_KEYS:
            return
        self._sort_mode = mode
        if not self.compact:
            self._prefs.set_sort_mode(mode)
        self.search()

    def set_filter(self, mode: str) -> None:
        if mode not in wp._FILTER_KEYS:
            return
        self._filter_mode = mode
        btn = self.filter_buttons.get(mode)
        if btn is not None and not btn.isChecked():
            btn.setChecked(True)
        self.search()

    def _sync_grid_size(self) -> None:
        side = self.icon_side
        if self.compact:
            self._card_width = side + 30
            self.list.setGridSize(QtCore.QSize(side + 34, side + 54))
            return
        vw = self.list.viewport().width()
        min_w = self._min_card_width
        if vw > min_w + 32:
            usable = max(min_w, vw - 18)
            cols = max(2, int(usable // min_w))
            cell_w = max(min_w, int(usable // cols))
        else:
            cell_w = min_w
        self._card_width = cell_w - 4
        self.list.setGridSize(QtCore.QSize(cell_w, side + 76))

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        if not self.compact:
            self._sync_grid_size()

    def eventFilter(self, obj, e):
        etype = e.type()
        lst = getattr(self, "list", None)
        if etype == QtCore.QEvent.KeyPress:
            if obj is self.search_edit and e.key() == Qt.Key_Escape and self.search_edit.text():
                self.search_edit.clear()
                self.search()
                return True
            if lst is not None and obj is lst and e.key() in (Qt.Key_Return, Qt.Key_Enter):
                cur = lst.currentItem()
                if cur is not None:
                    self._choose(cur)
                    return True
        if lst is not None and obj is lst.viewport() and not self.compact:
            if etype == QtCore.QEvent.MouseMove:
                idx = lst.indexAt(e.position().toPoint())
                self._set_hovered_key(idx.data(Qt.UserRole) if idx.isValid() else None)
            elif etype == QtCore.QEvent.Leave:
                self._set_hovered_key(None)
            elif etype == QtCore.QEvent.MouseButtonPress and e.button() == Qt.LeftButton:
                idx = lst.indexAt(e.position().toPoint())
                if idx.isValid():
                    key = idx.data(Qt.UserRole)
                    srect = _TileDelegate.star_rect(lst.visualRect(idx), compact=False)
                    if key and srect.adjusted(-4, -4, 4, 4).contains(e.position()):
                        self._prefs.toggle_favorite(key)
                        if self._filter_mode == "favorites":
                            self.search()
                        return True
        return super().eventFilter(obj, e)

    # ------------------------------------------------------------------ card hover & reveal animation
    def _set_hovered_key(self, key: str | None) -> None:
        if key == self._hovered_key:
            return
        self._hovered_key = key
        if not motion.enabled():
            self._hover_timer.stop()  # one still easing from before motion was turned off
            self._hover_vals.clear()
            if key is not None:
                self._hover_vals[key] = 1.0
            self.list.viewport().update()
            return
        if key is not None and key not in self._hover_vals:
            self._hover_vals[key] = 0.0
        self._last_hover_tick = time.perf_counter()
        if not self._hover_timer.isActive():
            self._hover_timer.start()

    def _hover_level(self, key: str | None, is_hovered: bool) -> float:
        if not key:
            return 0.0
        if not motion.enabled():
            return 1.0 if is_hovered else 0.0
        val = self._hover_vals.get(key)
        if val is None:
            return 1.0 if is_hovered else 0.0
        return wp.ease_out_cubic(val)

    def _tick_hover(self) -> None:
        if not motion.enabled() or not self._hover_vals:
            self._hover_vals.clear()
            self._hover_timer.stop()
            return
        now = time.perf_counter()
        dt = min(0.05, max(0.008, now - self._last_hover_tick))
        self._last_hover_tick = now
        step = (dt * 1000.0) / HOVER_MS
        active = False
        done = []
        for k, val in list(self._hover_vals.items()):
            target = 1.0 if k == self._hovered_key else 0.0
            if abs(target - val) <= step:
                val = target
            else:
                val += step if target > val else -step
                active = True
            if val <= 0.0 and target == 0.0:
                done.append(k)
            else:
                self._hover_vals[k] = val
        for k in done:
            self._hover_vals.pop(k, None)
        self.list.viewport().update()
        if not active:
            self._hover_timer.stop()

    def _reveal_alpha(self, key) -> float:
        started = self._reveals.get(key)
        if started is None or not motion.enabled():
            return 1.0
        t = (time.perf_counter() - started) * 1000.0 / REVEAL_MS
        if t >= 1.0:
            self._reveals.pop(key, None)
            return 1.0
        return 0.2 + 0.8 * wp.ease_out_cubic(t)

    def _tick_reveals(self) -> None:
        if not self._reveals or not motion.enabled():
            self._reveals.clear()
            self._reveal_timer.stop()
            return
        now = time.perf_counter()
        for k in [k for k, t0 in self._reveals.items() if (now - t0) * 1000.0 >= REVEAL_MS]:
            self._reveals.pop(k, None)
        self.list.viewport().update()
        if not self._reveals:
            self._reveal_timer.stop()

    def refresh(self):
        """Search again now if visible, otherwise wait until shown so hidden panels skip rendering."""
        if self.isVisible():
            self.search()
        else:
            self._stale = True

    def showEvent(self, event):
        super().showEvent(event)
        if not self.compact:
            self._sync_grid_size()
        if self._stale:
            QtCore.QTimer.singleShot(0, self.search)

    def _scrolled(self, value):
        if self._populating:
            return
        bar = self.list.verticalScrollBar()
        if self._shown < len(self._found) and value >= bar.maximum() - self.icon_side * 2:
            self.show_more()

    # ------------------------------------------------------------------ search, filter, sort
    def set_source(self, source):
        self.source = source
        if not self.compact and self._filter_mode in ("ground", "wall", "facade", "roof"):
            if source not in (None, "designs") and not (isinstance(source, str) and source.startswith(KIND)):
                self._filter_mode = "all"
                all_btn = self.filter_buttons.get("all")
                if all_btn is not None:
                    all_btn.setChecked(True)
        self.search()

    def _apply_filters_and_sort(self, items: list) -> list:
        mode = self._filter_mode if not self.compact else "all"
        if mode == "favorites":
            items = [it for it in items if self._prefs.is_favorite(it.key)]
        elif mode == "recent":
            order = {k: i for i, k in enumerate(self._prefs.recents())}
            items = sorted([it for it in items if it.key in order], key=lambda it: order[it.key])
        elif mode in ("ground", "wall", "facade", "roof"):
            items = [it for it in items if _design_place(it) == mode]

        sort_mode = self._sort_mode if not self.compact else "relevant"
        if sort_mode == "az":
            items = sorted(items, key=lambda it: it.name.lower())
        elif sort_mode == "za":
            items = sorted(items, key=lambda it: it.name.lower(), reverse=True)
        elif sort_mode == "favorites":
            items = sorted(items, key=lambda it: (0 if self._prefs.is_favorite(it.key) else 1, it.name.lower()))
        return items

    def search(self, text: str | None = None):
        """Show the items of the chosen place matching *text* plus any active filter/sort."""
        if text is not None and text != self.search_edit.text():
            self.search_edit.setText(text)
        self._typing.stop()
        self._stale = False
        self._scroller.stop()
        self._reveals.clear()
        self._reveal_timer.stop()
        self._hover_vals.clear()
        self._hovered_key = None
        self._hover_timer.stop()

        q = self.search_edit.text().strip()
        kind = self.source[len(KIND):] if isinstance(self.source, str) and self.source.startswith(KIND) else None
        sources = None if self.source is None else ("designs",) if kind else (self.source,)
        items = self.host.warehouse.items(sources)
        if kind:
            from .. import designs as ds

            keys = {f"design:{d.key}" for d in ds.in_category(kind)}
            items = [it for it in items if it.key in keys]
        self._found = self._apply_filters_and_sort(wh.search(items, q, sources))

        self._populating = True
        try:
            self.list.setUpdatesEnabled(False)
            self.list.clear()
            self.list.verticalScrollBar().setValue(0)
            self._items = {}
            self._shown = 0
        finally:
            self.list.setUpdatesEnabled(True)
            self._populating = False
        self.show_more()
        if not self.list.count():
            self.current_changed.emit(None)
        self._say(q)

    def show_more(self):
        start, end = self._shown, min(len(self._found), self._shown + PAGE)
        if start >= end:
            self.more_btn.setVisible(False)
            return
        new_page = getattr(self.host, "_wh_new_page", None)
        if new_page is not None:
            new_page()
        self._populating = True
        self.list.setUpdatesEnabled(False)
        try:
            dark = self._studio_palette.dark
            for it in self._found[start:end]:
                item = QtWidgets.QListWidgetItem(QtGui.QIcon(placeholder(it, self.icon_side, dark=dark)), it.name)
                item.setData(Qt.UserRole, it.key)
                place_code = _design_place(it)
                if place_code:
                    item.setData(_ROLE_PLACE, wp.PLACE_TAG.get(place_code, ""))
                if self.compact:
                    tip = [it.name, it.credit]
                    if size_text(it):
                        tip.append(size_text(it))
                    item.setToolTip(" · ".join(tip))
                self.list.addItem(item)
                self._items[it.key] = it
                sync = [True]
                self.host._wh_picture(it, lambda pm, item=item, key=it.key, s=sync: self._set_picture(item, pm, key, s[0]))
                sync[0] = False
            self._shown = end
            self.more_btn.setVisible(self._shown < len(self._found))
            if start == 0 and self.list.count():
                self.list.setCurrentRow(0)
        finally:
            self.list.setUpdatesEnabled(True)
            self._populating = False

    def _set_picture(self, item, pm, key: str | None = None, immediate: bool = False):
        if pm is None or pm.isNull():
            return
        try:
            item.setIcon(QtGui.QIcon(pm))
        except RuntimeError:
            return
        if not immediate and key is not None and motion.enabled() and self.isVisible():
            self._reveals[key] = time.perf_counter()
            if not self._reveal_timer.isActive():
                self._reveal_timer.start()

    def _say(self, q):
        n = len(self._found)
        where = _place_label(self.source)
        note = getattr(self.host, "_wh_list_note", "")
        filt = "" if self.compact or self._filter_mode == "all" else f" [{self._filter_mode}]"
        if self.source == "polyhaven" and not self.host.warehouse.polyhaven_items():
            text = note or "Poly Haven's list is not here yet."
        elif n:
            text = (
                f"{n} model{'s' if n != 1 else ''}"
                + (f" for “{q}”" if q else "")
                + ("" if self.source is None else f" in {where}")
                + filt
                + (": click one to place it" if self.compact else ": double-click or Place in model")
            )
        elif not self.compact and self._filter_mode == "favorites":
            text = "No favorites here yet — click the ★ on any model card to save it."
        elif not self.compact and self._filter_mode == "recent":
            text = "No recently placed models here yet."
        else:
            text = f"Nothing found for “{q}”" if q else f"Nothing in {where} yet."
        if note and self.source is None:
            text += " · " + note.split(":")[0] + ": Poly Haven's free models are left out for now."
        self.status.setText(text)

    def note(self, text: str):
        self.status.setText(text)

    def _item_of(self, list_item):
        return None if list_item is None else self._items.get(list_item.data(Qt.UserRole))

    def current(self):
        return self._item_of(self.list.currentItem())

    def shown(self) -> list:
        return [self.list.item(i).data(Qt.UserRole) for i in range(self.list.count())]

    def select_key(self, key: str) -> bool:
        for i in range(self.list.count()):
            if self.list.item(i).data(Qt.UserRole) == key:
                self.list.setCurrentRow(i)
                return True
        return False

    def _choose(self, list_item):
        it = self._item_of(list_item)
        if it is not None:
            self.chosen.emit(it)


# ------------------------------------------------------------------ main 3D Warehouse dialog
class WarehouseWindow(QtWidgets.QDialog):
    """The 3D Warehouse dialog: sidebar on the left, model gallery in the middle, and 3D details on the right."""

    def __init__(self, host, parent=None, query: str = "", prefs: wp.WarehousePrefs | None = None):
        self._explicit_dark: bool | None = None
        self._applied_dark: bool | None = None
        self._applying_theme = False
        self._page_fade_anim = None
        super().__init__(parent)
        self.setObjectName("WarehouseWindow")
        self.setProperty("glass", "none")  # keep app glass / festive overlays out of this dialog
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setWindowTitle("3D Warehouse")
        self.setModal(False)
        self.resize(1220, 780)
        self.host = host
        self.web = None
        self._prefs = prefs if prefs is not None else wp.prefs()
        self._studio_palette = wp.studio_palette(self)
        self._design_scale = 1.0

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(14, 12, 14, 12)
        outer.setSpacing(10)

        outer.addWidget(self._make_header())

        body = QtWidgets.QHBoxLayout()
        body.setSpacing(10)
        body.addWidget(self._make_sidebar())

        gallery_card = QtWidgets.QFrame()
        gallery_card.setObjectName("WarehouseGalleryCard")
        gal_lay = QtWidgets.QVBoxLayout(gallery_card)
        gal_lay.setContentsMargins(10, 10, 10, 10)
        gal_lay.setSpacing(0)

        self.stack = QtWidgets.QStackedWidget()
        self.browser = WarehouseBrowser(host, prefs=self._prefs)
        self.browser.chosen.connect(self._place_item)
        self.browser.current_changed.connect(self._show_details)
        self.stack.addWidget(self.browser)
        self.sketchup_page = self._make_sketchup_page()
        self.stack.addWidget(self.sketchup_page)
        from .community_panel import CommunityView

        self.community_page = CommunityView()
        self.community_page.refresh_clicked.connect(lambda: host.refresh_community(force=True))
        self.community_page.chosen.connect(lambda e: host.start_preset(e))
        self.community_page.share_clicked.connect(lambda: host.share_selection())
        if hasattr(self.community_page, "online_setup_clicked") and hasattr(host, "open_community_online_setup"):
            self.community_page.online_setup_clicked.connect(lambda: host.open_community_online_setup())
        self.community_page.report_clicked.connect(lambda e: host.report_preset(e))
        self.community_page.remove_clicked.connect(lambda e: host._remove_community_download(e))
        self.stack.addWidget(self.community_page)
        gal_lay.addWidget(self.stack)
        body.addWidget(gallery_card, 1)

        self.details = self._make_details()
        body.addWidget(self.details)
        outer.addLayout(body, 1)
        outer.addWidget(self._make_footer())

        for key, btn in self.density_buttons.items():
            btn.clicked.connect(lambda _c=False, k=key: self.browser.set_density(k))
        self.sort_box.currentIndexChanged.connect(lambda i: self.browser.set_sort_mode(self.sort_box.itemData(i)))
        self._prefs.changed.connect(self._sync_inspector_star)

        self._find_shortcut = QtGui.QShortcut(QtGui.QKeySequence("Ctrl+F"), self)
        self._find_shortcut.activated.connect(self._focus_search)
        self._slash_shortcut = QtGui.QShortcut(QtGui.QKeySequence("/"), self)
        self._slash_shortcut.activated.connect(self._focus_search_if_idle)

        self._apply_studio_theme(force=True)
        self.browser.search_edit.setText(query or "")
        self.places.setCurrentRow(0)

    def _make_header(self) -> QtWidgets.QFrame:
        from .. import designs as ds

        card = QtWidgets.QFrame()
        card.setObjectName("WarehouseHeader")
        head = QtWidgets.QHBoxLayout(card)
        head.setContentsMargins(14, 10, 14, 10)
        head.setSpacing(10)

        emblem = QtWidgets.QLabel()
        emblem.setPixmap(wp.draw_cube_emblem(28))
        emblem.setFixedSize(28, 28)
        head.addWidget(emblem)

        title_col = QtWidgets.QVBoxLayout()
        title_col.setContentsMargins(0, 0, 0, 0)
        title_col.setSpacing(1)
        title_row = QtWidgets.QHBoxLayout()
        title_row.setSpacing(7)
        title = QtWidgets.QLabel("3D Warehouse")
        title.setObjectName("WarehouseTitle")
        title_row.addWidget(title)
        pro_badge = QtWidgets.QLabel("PRO")
        pro_badge.setObjectName("WarehouseProBadge")
        title_row.addWidget(pro_badge)
        title_row.addStretch(1)
        title_col.addLayout(title_row)

        sub = QtWidgets.QLabel(f"{len(ds.DESIGNS)} parametric designs · Free Poly Haven CC0 · Local & SketchUp models")
        sub.setObjectName("WarehouseSubtitle")
        _scale_font(sub, 0.88)
        title_col.addWidget(sub)
        head.addLayout(title_col, 1)

        self.density_group_box = QtWidgets.QFrame()
        self.density_group_box.setObjectName("WarehouseDensityGroup")
        dg_lay = QtWidgets.QHBoxLayout(self.density_group_box)
        dg_lay.setContentsMargins(3, 3, 3, 3)
        dg_lay.setSpacing(2)
        self.density_buttons: dict[str, QtWidgets.QPushButton] = {}
        self._density_group = QtWidgets.QButtonGroup(self)
        self._density_group.setExclusive(True)
        for key, label, _side, _minw in wp.DENSITIES:
            b = QtWidgets.QPushButton(label)
            b.setProperty("whSeg", True)
            b.setCheckable(True)
            b.setAutoDefault(False)
            b.setCursor(Qt.PointingHandCursor)
            b.setChecked(key == self._prefs.density)
            self._density_group.addButton(b)
            self.density_buttons[key] = b
            dg_lay.addWidget(b)
        head.addWidget(self.density_group_box)

        self.sort_box = QtWidgets.QComboBox()
        self.sort_box.setObjectName("WarehouseSort")
        self.sort_box.setCursor(Qt.PointingHandCursor)
        self.sort_box.view().window().setProperty("glass", "none")
        for key, label in wp.SORT_MODES:
            self.sort_box.addItem(label, key)
        idx = self.sort_box.findData(self._prefs.sort_mode)
        if idx >= 0:
            self.sort_box.setCurrentIndex(idx)
        head.addWidget(self.sort_box)

        hint = QtWidgets.QLabel("Ctrl+F · Esc")
        hint.setObjectName("WarehouseShortcutHint")
        _scale_font(hint, 0.86)
        head.addWidget(hint)
        return card

    def _make_sidebar(self) -> QtWidgets.QFrame:
        from .. import designs as ds

        card = QtWidgets.QFrame()
        card.setObjectName("WarehouseSidebarCard")
        card.setFixedWidth(244)
        sb_lay = QtWidgets.QVBoxLayout(card)
        sb_lay.setContentsMargins(4, 4, 4, 4)

        self.places = _PlacesList(get_palette=lambda: self._studio_palette)
        self.places.setObjectName("WarehousePlaces")
        self.places.setVerticalScrollMode(QtWidgets.QAbstractItemView.ScrollPerPixel)
        self.places.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.places.setMouseTracking(True)
        self.places.viewport().setMouseTracking(True)
        self.places.viewport().setCursor(Qt.PointingHandCursor)
        self.places.setItemDelegate(_PlacesDelegate(self.places, get_palette=lambda: self._studio_palette))
        self._places_scroller = SmoothWheelScroller(self.places, step_px=60.0)

        for source, label, tip in PLACES:
            it = QtWidgets.QListWidgetItem(label)
            it.setData(Qt.UserRole, source)
            if source == "designs":
                it.setData(_ROLE_BADGE, len(ds.DESIGNS))
            it.setToolTip(tip)
            self.places.addItem(it)

        com = QtWidgets.QListWidgetItem("Community")
        com.setData(Qt.UserRole, COMMUNITY_PAGE)
        com.setToolTip("Models other SketchMapper users shared with everyone: click one to place it")
        self.places.addItem(com)

        def gap():
            sep = QtWidgets.QListWidgetItem("")
            sep.setFlags(Qt.NoItemFlags)
            sep.setSizeHint(QtCore.QSize(10, 12))
            self.places.addItem(sep)

        gap()
        for source, label, tip, indented in kind_places():
            it = QtWidgets.QListWidgetItem(("      " if indented else "") + label)
            it.setToolTip(tip)
            if source is None:
                it.setFlags(Qt.ItemIsEnabled)
                it.setData(_ROLE_HEADER, True)
                font = it.font()
                font.setBold(True)
                it.setFont(font)
            else:
                it.setData(Qt.UserRole, source)
                it.setData(_ROLE_INDENT, bool(indented))
                kind = source[len(KIND):] if source.startswith(KIND) else ""
                if kind and kind in ds.CATEGORIES:
                    it.setData(_ROLE_BADGE, len(ds.in_category(kind)))
            self.places.addItem(it)

        gap()
        su = QtWidgets.QListWidgetItem("SketchUp 3D Warehouse ↗")
        su.setData(Qt.UserRole, SKETCHUP_PAGE)
        su.setToolTip("Trimble's 3D Warehouse: search it in your browser (or here) with your own Trimble ID; what "
                      "you download comes in by itself")
        self.places.addItem(su)
        self.places.currentItemChanged.connect(lambda cur, _p: self._place_changed(cur))
        sb_lay.addWidget(self.places)
        return card

    def _make_footer(self) -> QtWidgets.QFrame:
        card = QtWidgets.QFrame()
        card.setObjectName("WarehouseFooter")
        foot = QtWidgets.QHBoxLayout(card)
        foot.setContentsMargins(12, 8, 12, 8)
        foot.setSpacing(8)
        self.save_btn = _ghost_button(
            "Save selection to My warehouse…",
            "Keep what is selected in My warehouse to place in any design",
            lambda: self.host.save_to_my_warehouse(),
        )
        self.share_btn = _ghost_button(
            "Share to the community…",
            "Share what is selected with every SketchMapper user (Community)",
            lambda: self.host.share_selection(),
        )
        self.file_btn = _ghost_button(
            "Bring in a file…",
            "Add a model file (.skp, .dae, .kmz, .glb, .obj, .zip …) to Downloaded and place it",
            lambda: self.host.bring_in_warehouse_file_dialog(),
        )
        self.refresh_btn = _ghost_button(
            "Refresh",
            "Fetch Poly Haven's list again and rescan local model folders",
            lambda: self.host.refresh_warehouse(force=True),
        )
        for btn in (self.save_btn, self.share_btn, self.file_btn, self.refresh_btn):
            foot.addWidget(btn)
        foot.addStretch(1)
        self.credit = QtWidgets.QLabel(f'<a href="{wh.PH_SITE}">{wh.PH_CREDIT}</a> · SketchUp 3D Warehouse is '
                                       "Trimble's")
        self.credit.setObjectName("WarehouseCredit")
        self.credit.setOpenExternalLinks(True)
        self.credit.setProperty("muted", True)
        foot.addWidget(self.credit)
        return card

    def setPalette(self, palette: QtGui.QPalette) -> None:
        self._explicit_dark = wp.is_dark_palette(palette)
        super().setPalette(palette)
        if not self._applying_theme and hasattr(self, "browser"):
            self._apply_studio_theme()

    def _apply_studio_theme(self, *, force: bool = False) -> None:
        if self._applying_theme:
            return
        pal = wp.studio_palette(self, dark=self._explicit_dark)
        if not force and self._applied_dark == pal.dark and self.styleSheet():
            return
        self._applying_theme = True
        try:
            self._studio_palette = pal
            self._applied_dark = pal.dark
            self.setStyleSheet(wp.warehouse_stylesheet(pal))
            self.browser.apply_palette(pal)
            self.preview_stage.apply_palette(pal)
            self._refresh_sketchup_icons(pal)
            link_col = "#60a5fa" if pal.dark else pal.accent
            self.credit.setText(
                f'<a href="{wh.PH_SITE}" style="color:{link_col}; text-decoration:none;">{wh.PH_CREDIT}</a>'
                " · SketchUp 3D Warehouse is Trimble's"
            )
            self.places.viewport().update()
            self.update()
        finally:
            self._applying_theme = False

    def changeEvent(self, event: QtCore.QEvent) -> None:
        super().changeEvent(event)
        if self._applying_theme or not hasattr(self, "browser"):
            return
        etype = event.type()
        if etype in (QtCore.QEvent.ApplicationPaletteChange, QtCore.QEvent.StyleChange):
            self._explicit_dark = None
            self._apply_studio_theme()
        elif etype == QtCore.QEvent.PaletteChange:
            self._apply_studio_theme()

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        # Paint an opaque backing so festive overlays never bleed through
        p = QtGui.QPainter(self)
        p.fillRect(self.rect(), QtGui.QColor(self._studio_palette.canvas))
        p.end()
        super().paintEvent(event)

    def _fade_stack(self) -> None:
        if not motion.enabled() or not self.isVisible():
            return
        if self._page_fade_anim is not None:
            self._page_fade_anim.stop()
            self._page_fade_anim = None
        effect = QtWidgets.QGraphicsOpacityEffect(self.stack)
        effect.setOpacity(0.72)
        self.stack.setGraphicsEffect(effect)

        def clean():
            self._page_fade_anim = None
            if self.stack.graphicsEffect() is effect:
                self.stack.setGraphicsEffect(None)

        self._page_fade_anim = motion.animate(effect, b"opacity", 1.0, ms=135, curve=motion.SMOOTH,
                                              start=0.72, done=clean)

    def hideEvent(self, event: QtGui.QHideEvent) -> None:
        if self._page_fade_anim is not None:
            self._page_fade_anim.stop()
            self._page_fade_anim = None
        self.stack.setGraphicsEffect(None)
        super().hideEvent(event)

    def _focus_search(self) -> None:
        edit = self.su_search if self.stack.currentWidget() is self.sketchup_page else self.browser.search_edit
        edit.setFocus(Qt.ShortcutFocusReason)
        edit.selectAll()

    def _focus_search_if_idle(self) -> None:
        focus = QtWidgets.QApplication.focusWidget()
        if isinstance(focus, (QtWidgets.QLineEdit, QtWidgets.QTextEdit, QtWidgets.QPlainTextEdit,
                              QtWidgets.QAbstractSpinBox)):
            return
        self._focus_search()

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        if event.key() == Qt.Key_Escape:
            if self.stack.currentWidget() is self.browser and self.browser.search_edit.text():
                self.browser.search_edit.clear()
                self.browser.search()
                event.accept()
                return
            if self.stack.currentWidget() is self.sketchup_page and self.su_search.text():
                self.su_search.clear()
                event.accept()
                return
        super().keyPressEvent(event)

    # ------------------------------------------------------------------ details pane
    def _make_details(self) -> QtWidgets.QWidget:
        box = QtWidgets.QFrame()
        box.setObjectName("WarehouseDetails")
        box.setFixedWidth(320)
        v = QtWidgets.QVBoxLayout(box)
        v.setContentsMargins(12, 12, 12, 12)
        v.setSpacing(9)

        self.preview_stage = wp.InteractivePreviewStage()
        self.preview_stage.favorite_toggled.connect(self._toggle_favorite_from_inspector)
        self.d_picture = self.preview_stage.label
        v.addWidget(self.preview_stage, 0, Qt.AlignHCenter)

        self.d_name = QtWidgets.QLabel()
        self.d_name.setObjectName("WarehouseDetailName")
        self.d_name.setWordWrap(True)
        v.addWidget(self.d_name)

        meta_row = QtWidgets.QHBoxLayout()
        meta_row.setSpacing(5)
        self.meta_source = QtWidgets.QLabel()
        self.meta_source.setProperty("whMetaAccent", True)
        self.meta_category = QtWidgets.QLabel()
        self.meta_category.setProperty("whMetaPill", True)
        self.meta_place = QtWidgets.QLabel()
        self.meta_place.setProperty("whMetaPill", True)
        for lbl in (self.meta_source, self.meta_category, self.meta_place):
            lbl.setVisible(False)
            meta_row.addWidget(lbl)
        meta_row.addStretch(1)
        v.addLayout(meta_row)

        self.d_facts = QtWidgets.QLabel()
        self.d_facts.setObjectName("WarehouseDetailFacts")
        self.d_facts.setWordWrap(True)
        self.d_facts.setTextFormat(Qt.PlainText)
        v.addWidget(self.d_facts)

        self.d_text = QtWidgets.QLabel()
        self.d_text.setObjectName("WarehouseDetailText")
        self.d_text.setWordWrap(True)
        self.d_text.setTextFormat(Qt.PlainText)
        v.addWidget(self.d_text)

        self.scale_bar = QtWidgets.QFrame()
        self.scale_bar.setObjectName("WarehouseScaleBar")
        sc_lay = QtWidgets.QHBoxLayout(self.scale_bar)
        sc_lay.setContentsMargins(8, 5, 6, 5)
        sc_lay.setSpacing(4)
        sc_lbl = QtWidgets.QLabel("Scale")
        sc_lbl.setProperty("muted", True)
        _scale_font(sc_lbl, 0.88, bold=True)
        sc_lay.addWidget(sc_lbl)
        sc_lay.addStretch(1)
        self.scale_buttons: dict[float, QtWidgets.QPushButton] = {}
        self._scale_group = QtWidgets.QButtonGroup(self)
        self._scale_group.setExclusive(True)
        for factor, label in wp.SCALE_PRESETS:
            sb = QtWidgets.QPushButton(label)
            sb.setProperty("whSeg", True)
            sb.setCheckable(True)
            sb.setAutoDefault(False)
            sb.setCursor(Qt.PointingHandCursor)
            sb.setChecked(abs(factor - 1.0) < 1e-6)
            sb.clicked.connect(lambda _c=False, f=factor: self._set_design_scale(f))
            self._scale_group.addButton(sb)
            self.scale_buttons[factor] = sb
            sc_lay.addWidget(sb)
        self.scale_bar.setVisible(False)
        v.addWidget(self.scale_bar)

        v.addStretch(1)

        self.place_btn = QtWidgets.QPushButton("Place in model")
        self.place_btn.setObjectName("WarehousePlace")
        self.place_btn.setProperty("primary", True)
        self.place_btn.setDefault(True)
        self.place_btn.setCursor(Qt.PointingHandCursor)
        self.place_btn.setMinimumHeight(40)
        self.place_btn.setToolTip("Then click the ground, a floor or a roof (Ctrl+click places more, Esc stops)")
        self.place_btn.clicked.connect(self._place_current)
        v.addWidget(self.place_btn)

        row = QtWidgets.QHBoxLayout()
        row.setSpacing(6)
        self.page_btn = _ghost_button("Web page", clicked=self._open_page)
        self.remove_btn = _ghost_button("Remove from this PC", clicked=self._remove_current)
        row.addWidget(self.page_btn)
        row.addWidget(self.remove_btn)
        v.addLayout(row)

        self._show_details(None)
        return box

    def _make_sketchup_page(self) -> QtWidgets.QWidget:
        from . import warehouse_web as web

        page = QtWidgets.QWidget()
        page.setObjectName("WarehouseSketchUp")
        self.su_layout = v = QtWidgets.QVBoxLayout(page)
        v.setContentsMargins(6, 4, 6, 4)
        v.setSpacing(10)

        hero = QtWidgets.QFrame()
        hero.setObjectName("SketchUpHeroCard")
        hl = QtWidgets.QVBoxLayout(hero)
        hl.setContentsMargins(16, 14, 16, 14)
        hl.setSpacing(10)

        top_row = QtWidgets.QHBoxLayout()
        top_row.setSpacing(12)
        self._su_emblem = QtWidgets.QLabel()
        self._su_emblem.setFixedSize(36, 36)
        top_row.addWidget(self._su_emblem)

        title_col = QtWidgets.QVBoxLayout()
        title_col.setContentsMargins(0, 0, 0, 0)
        title_col.setSpacing(2)
        head = QtWidgets.QLabel("SketchUp 3D Warehouse")
        head.setObjectName("SketchUpTitle")
        title_col.addWidget(head)
        self.su_subtitle = QtWidgets.QLabel(
            "Search Trimble's library with your Trimble ID — downloads auto-import ready to place."
        )
        self.su_subtitle.setObjectName("SketchUpSubtitle")
        self.su_subtitle.setWordWrap(True)
        title_col.addWidget(self.su_subtitle)
        top_row.addLayout(title_col, 1)

        self.su_back_btn = _ghost_button(
            "← Studio",
            "Return to the quick-launch cards",
            self._hide_sketchup_web,
            auto_default=False,
            name="SketchUpBackStudio",
        )
        self.su_back_btn.setVisible(False)
        top_row.addWidget(self.su_back_btn, 0, Qt.AlignVCenter)

        self.su_watch_pill = QtWidgets.QLabel("● Auto-import active")
        self.su_watch_pill.setObjectName("SketchUpWatchPill")
        self.su_watch_pill.setProperty("suWatchState", "on")
        top_row.addWidget(self.su_watch_pill, 0, Qt.AlignVCenter)
        hl.addLayout(top_row)

        search_row = QtWidgets.QHBoxLayout()
        search_row.setSpacing(8)
        self.su_search = QtWidgets.QLineEdit()
        self.su_search.setObjectName("SketchUpSearch")
        self.su_search.setMinimumHeight(38)
        self.su_search.setPlaceholderText("Search 3D Warehouse: bench, palm tree, car, lamp post…")
        self.su_search.setClearButtonEnabled(True)
        self.su_search.returnPressed.connect(lambda: self.host.open_sketchup_warehouse(self.su_search.text()))
        search_row.addWidget(self.su_search, 1)

        self.su_browser_btn = QtWidgets.QPushButton("Search in my browser")
        self.su_browser_btn.setObjectName("SketchUpInBrowser")
        self.su_browser_btn.setProperty("primary", True)
        self.su_browser_btn.setAutoDefault(False)
        self.su_browser_btn.setCursor(Qt.PointingHandCursor)
        self.su_browser_btn.setMinimumHeight(38)
        self.su_browser_btn.setToolTip("Opens the search in your own browser, where you are signed in to Trimble")
        self.su_browser_btn.clicked.connect(lambda: self.host.open_sketchup_warehouse(self.su_search.text()))
        search_row.addWidget(self.su_browser_btn)

        self.su_inside_btn = _ghost_button(
            "Show it here",
            "3D Warehouse inside SketchMapper: sign in with your own Trimble ID; a download comes straight in. "
            "If signing in doesn't work here, use your browser.",
            lambda: self.show_web(self.su_search.text()),
            auto_default=False,
            name="SketchUpInside",
        )
        self.su_inside_btn.setMinimumHeight(38)
        self.su_inside_btn.setVisible(web.available())
        search_row.addWidget(self.su_inside_btn)
        hl.addLayout(search_row)

        self.su_chips_bar = QtWidgets.QWidget()
        chips_lay = QtWidgets.QHBoxLayout(self.su_chips_bar)
        chips_lay.setContentsMargins(0, 2, 0, 0)
        chips_lay.setSpacing(6)
        pop_lbl = QtWidgets.QLabel("Popular:")
        pop_lbl.setProperty("suMuted", True)
        chips_lay.addWidget(pop_lbl)
        self.su_quick_chips: dict[str, QtWidgets.QPushButton] = {}
        for label in wp.SKETCHUP_CHIPS:
            chip = QtWidgets.QPushButton(label)
            chip.setProperty("suChip", True)
            chip.setAutoDefault(False)
            chip.setCursor(Qt.PointingHandCursor)
            chip.clicked.connect(lambda _c=False, q=label: self._launch_sketchup_query(q))
            self.su_quick_chips[label] = chip
            chips_lay.addWidget(chip)
        chips_lay.addStretch(1)
        hl.addWidget(self.su_chips_bar)
        v.addWidget(hero)

        self.su_status = _AutoHideLabel("")
        self.su_status.setObjectName("SketchUpStatus")
        self.su_status.setWordWrap(True)
        self.su_status.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Maximum)
        self.su_status.setVisible(False)
        v.addWidget(self.su_status)

        self.su_bento = QtWidgets.QWidget()
        self.su_bento.setObjectName("SketchUpBento")
        bento = QtWidgets.QHBoxLayout(self.su_bento)
        bento.setContentsMargins(0, 0, 0, 0)
        bento.setSpacing(10)
        bento.addWidget(self._make_su_watcher_card(), 1)
        bento.addWidget(self._make_su_categories_card(), 1)
        bento.addWidget(self._make_su_formats_card(), 1)
        v.addWidget(self.su_bento, 1)

        self.su_holder = QtWidgets.QVBoxLayout()
        self.su_holder.setContentsMargins(0, 0, 0, 0)
        v.addLayout(self.su_holder, 0)
        self._refresh_sketchup_icons(self._studio_palette)
        return page

    @staticmethod
    def _su_bento_card(name: str, kicker: str, title: str) -> tuple[QtWidgets.QFrame, QtWidgets.QVBoxLayout]:
        card = QtWidgets.QFrame()
        card.setObjectName(name)
        card.setProperty("suBentoCard", True)
        lay = QtWidgets.QVBoxLayout(card)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(9)
        for text, prop in ((kicker, "suKicker"), (title, "suCardTitle")):
            lbl = QtWidgets.QLabel(text)
            lbl.setProperty(prop, True)
            lay.addWidget(lbl)
        return card, lay

    def _make_su_watcher_card(self) -> QtWidgets.QFrame:
        card, wl = self._su_bento_card("SketchUpWatcherCard", "LIVE DOWNLOADS WATCHER", "Auto-Import Downloads")

        self.watch_box = QtWidgets.QCheckBox("Watch Downloads && auto-import")
        self.watch_box.setObjectName("WatchDownloads")
        self.watch_box.setChecked(True)
        self.watch_box.setCursor(Qt.PointingHandCursor)
        self.watch_box.toggled.connect(lambda on: self.host._wh_watch_box(on))
        wl.addWidget(self.watch_box)

        folder_box = QtWidgets.QFrame()
        folder_box.setObjectName("SketchUpFolderBox")
        fl = QtWidgets.QVBoxLayout(folder_box)
        fl.setContentsMargins(10, 8, 10, 8)
        fl.setSpacing(2)
        f_kicker = QtWidgets.QLabel("WATCHING FOLDER")
        f_kicker.setProperty("suMuted", True)
        _scale_font(f_kicker, 0.78, bold=True)
        fl.addWidget(f_kicker)
        self.su_folder_label = QtWidgets.QLabel("")
        self.su_folder_label.setObjectName("SketchUpFolderPath")
        self.su_folder_label.setWordWrap(True)
        self.su_folder_label.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Maximum)
        fl.addWidget(self.su_folder_label)
        wl.addWidget(folder_box)

        steps = (
            ("1", "Search & Download", "Pick Download on Trimble 3D Warehouse"),
            ("2", "Auto-Detected", "Watcher catches new model files"),
            ("3", "Click to Place", "Lands on cursor & under Downloaded"),
        )
        for num, heading, desc in steps:
            srow = QtWidgets.QHBoxLayout()
            srow.setSpacing(8)
            badge = QtWidgets.QLabel(num)
            badge.setProperty("suStepBadge", True)
            badge.setAlignment(Qt.AlignCenter)
            badge.setFixedSize(20, 20)
            srow.addWidget(badge, 0, Qt.AlignTop)
            stext = QtWidgets.QLabel(f"<b>{heading}</b> — {desc}")
            stext.setProperty("suMuted", True)
            stext.setWordWrap(True)
            srow.addWidget(stext, 1)
            wl.addLayout(srow)

        wl.addStretch(1)
        self.su_watcher_status = QtWidgets.QLabel("● Listening for new models")
        self.su_watcher_status.setObjectName("SketchUpWatcherStatus")
        self.su_watcher_status.setProperty("suWatchState", "on")
        wl.addWidget(self.su_watcher_status)
        return card

    def _make_su_categories_card(self) -> QtWidgets.QFrame:
        card, cl = self._su_bento_card("SketchUpCategoriesCard", "QUICK CATEGORY STARTERS", "Jump into a topic")
        cat_sub = QtWidgets.QLabel("One click opens pre-filtered results in Trimble 3D Warehouse.")
        cat_sub.setProperty("suMuted", True)
        cat_sub.setWordWrap(True)
        cl.addWidget(cat_sub)

        cat_grid = QtWidgets.QGridLayout()
        cat_grid.setHorizontalSpacing(8)
        cat_grid.setVerticalSpacing(10)
        self.su_category_buttons: dict[str, QtWidgets.QPushButton] = {}
        for i, (key, label, _color) in enumerate(wp.SKETCHUP_CATEGORIES):
            btn = QtWidgets.QPushButton(label)
            btn.setProperty("suCatBtn", True)
            btn.setAutoDefault(False)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setMinimumHeight(52)
            btn.setIconSize(QtCore.QSize(24, 24))
            btn.clicked.connect(lambda _c=False, q=label: self._launch_sketchup_query(q))
            self.su_category_buttons[key] = btn
            cat_grid.addWidget(btn, i // 2, i % 2)
        cl.addLayout(cat_grid)
        cl.addStretch(1)
        cat_tip = QtWidgets.QLabel("Tip: download any model and it appears under Downloaded automatically.")
        cat_tip.setProperty("suMuted", True)
        cat_tip.setWordWrap(True)
        cl.addWidget(cat_tip)
        return card

    def _make_su_formats_card(self) -> QtWidgets.QFrame:
        card, ml = self._su_bento_card("SketchUpFormatsCard", "FORMATS & LOCAL IMPORT", "Supported file formats")

        fmt_grid = QtWidgets.QGridLayout()
        fmt_grid.setSpacing(6)
        for i, (label, is_native) in enumerate(wp.SKETCHUP_FORMATS):
            pill = QtWidgets.QLabel(f"✓ {label}")
            pill.setProperty("suFormatNative" if is_native else "suFormatPill", True)
            pill.setAlignment(Qt.AlignCenter)
            fmt_grid.addWidget(pill, i // 2, i % 2)
        ml.addLayout(fmt_grid)

        self.su_note = QtWidgets.QLabel(
            "SketchUp 2021 and newer .skp files open as they are. For an older model pick Collada (.dae) or Google "
            "Earth (.kmz) when you download, or set up the SketchUp SDK (☰ File › SketchUp files…)."
        )
        self.su_note.setWordWrap(True)
        self.su_note.setProperty("muted", True)
        self.su_note.setProperty("suMuted", True)
        ml.addWidget(self.su_note)

        ml.addStretch(1)
        import_box = QtWidgets.QFrame()
        import_box.setObjectName("SketchUpImportBox")
        il = QtWidgets.QVBoxLayout(import_box)
        il.setContentsMargins(10, 10, 10, 10)
        il.setSpacing(6)
        imp_lbl = QtWidgets.QLabel("Already have a 3D model file on disk?")
        imp_lbl.setProperty("suMuted", True)
        imp_lbl.setWordWrap(True)
        il.addWidget(imp_lbl)
        self.su_import_btn = _ghost_button(
            "Bring in a file…",
            "Add a local model file (.skp, .dae, .kmz, .glb, .obj, .zip …) to Downloaded and place it",
            lambda: self.host.bring_in_warehouse_file_dialog(),
            auto_default=False,
            name="SketchUpBringInFile",
        )
        il.addWidget(self.su_import_btn)
        ml.addWidget(import_box)
        return card

    def _refresh_sketchup_icons(self, pal: wp.StudioPalette) -> None:
        if hasattr(self, "_su_emblem"):
            self._su_emblem.setPixmap(wp.draw_globe_emblem(36, dark=pal.dark))
        for key, _label, color in wp.SKETCHUP_CATEGORIES:
            btn = getattr(self, "su_category_buttons", {}).get(key)
            if btn is not None:
                btn.setIcon(wp.draw_category_icon(key, color, dark=pal.dark, size=24))

    def _launch_sketchup_query(self, query: str) -> None:
        self.su_search.setText(query)
        self.host.open_sketchup_warehouse(query)

    def _set_sketchup_web_mode(self, open_web: bool) -> None:
        self.su_bento.setVisible(not open_web)
        self.su_chips_bar.setVisible(not open_web)
        self.su_subtitle.setVisible(not open_web)
        self.su_note.setVisible(not open_web)
        self.su_back_btn.setVisible(open_web)
        self.su_layout.setStretchFactor(self.su_bento, 0 if open_web else 1)
        self.su_layout.setStretchFactor(self.su_holder, 1 if open_web else 0)

    def _hide_sketchup_web(self) -> None:
        if self.web is not None:
            self.web.hide()
        self._set_sketchup_web_mode(False)

    def set_watch_text(self, folder, on: bool):
        self.watch_box.blockSignals(True)
        self.watch_box.setChecked(on)
        self.watch_box.blockSignals(False)
        self.watch_box.setText("Watch Downloads && auto-import")
        self.watch_box.setToolTip(f"Watch my Downloads folder ({folder}) and bring in new models")
        self.su_folder_label.setText(str(folder))
        state = "on" if on else "off"
        self.su_watch_pill.setText("● Auto-import active" if on else "○ Auto-import paused")
        self.su_watcher_status.setText("● Listening for new models" if on else "○ Auto-import paused")
        for pill in (self.su_watch_pill, self.su_watcher_status):
            pill.setProperty("suWatchState", state)
            pill.style().unpolish(pill)
            pill.style().polish(pill)
            pill.update()

    def show_web(self, query: str = "") -> bool:
        """3D Warehouse inside the window (Qt WebEngine); False when not installed."""
        from . import warehouse_web as web

        if not web.available():
            return False
        if self.web is None:
            self.web = web.WarehouseWeb(self.host.warehouse.folder, web.search_url(query), self)
            self.web.downloaded.connect(lambda path: self.host.bring_in_warehouse_file(path, wh.SKETCHUP))
            self.web.note.connect(self.su_status.setText)
            self.su_holder.addWidget(self.web, 1)
        else:
            self.web.go(web.search_url(query))
        self._set_sketchup_web_mode(True)
        self.web.show()
        return True

    # ------------------------------------------------------------------ navigation & details
    def _place_changed(self, cur):
        if cur is None:
            return
        source = cur.data(Qt.UserRole)
        if source == SKETCHUP_PAGE:
            self.stack.setCurrentWidget(self.sketchup_page)
            self.details.setVisible(False)
            if self.browser.search_edit.text().strip():
                self.su_search.setText(self.browser.search_edit.text().strip())
            self._fade_stack()
            return
        if source == COMMUNITY_PAGE:
            self.stack.setCurrentWidget(self.community_page)
            self.details.setVisible(False)
            self.host.refresh_community()
            self._fade_stack()
            return
        self.stack.setCurrentWidget(self.browser)
        self.details.setVisible(True)
        self.browser.set_source(source)
        self._fade_stack()

    def open_place(self, source):
        for i in range(self.places.count()):
            if self.places.item(i).data(Qt.UserRole) == source and self.places.item(i).flags() & Qt.ItemIsEnabled:
                self.places.setCurrentRow(i)
                return True
        return False

    def _toggle_favorite_from_inspector(self, key: str) -> None:
        self._prefs.toggle_favorite(key)
        if self.browser._filter_mode == "favorites":
            self.browser.search()

    def _sync_inspector_star(self) -> None:
        cur = self.current()
        if cur is not None:
            self.preview_stage.set_starred(self._prefs.is_favorite(cur.key))

    def _set_design_scale(self, factor: float) -> None:
        self._design_scale = float(factor)
        cur = self.current()
        if cur is not None and cur.source == "designs":
            self._fill_facts(cur)

    def _is_downloaded(self, it: wh.Item) -> bool:
        return it.source in ("polyhaven", "files", "mine", "folder") and self.host.warehouse.downloaded(it) is not None

    def _fill_facts(self, it: wh.Item) -> None:
        scale = self._design_scale if it.source == "designs" else 1.0
        pct = round(scale * 100)
        facts = [it.credit]
        if it.category:
            facts.append(it.category)
        st = size_text(it, scale)
        if st:
            facts.append(f"Size {st}" + (f" ({pct}%)" if pct != 100 else ""))
        elif it.source == "designs" and pct != 100:
            facts.append(f"Scale ({pct}%)")
        if it.triangles:
            facts.append(f"{it.triangles:,} triangles")
        if it.source == "polyhaven":
            facts.append("Downloaded: places with no internet" if self._is_downloaded(it)
                         else "Downloads once when placed (CC0)")
        self.d_facts.setText("\n".join(facts))

    def _show_details(self, it):
        self._current = it
        self._design_scale = 1.0
        if 1.0 in self.scale_buttons:
            self.scale_buttons[1.0].setChecked(True)
        has = it is not None
        for w in (self.place_btn, self.page_btn, self.remove_btn):
            w.setEnabled(has)
        if not has:
            self.preview_stage.set_item(None, starred=False)
            self.d_picture.setGraphicsEffect(None)
            self.d_picture.setPixmap(QtGui.QPixmap())
            self.d_name.setText("")
            for lbl in (self.meta_source, self.meta_category, self.meta_place):
                lbl.setVisible(False)
            self.scale_bar.setVisible(False)
            self.d_facts.setText("Pick a model to inspect it in 3D here.")
            self.d_text.setText("")
            return

        self.preview_stage.set_item(it, starred=self._prefs.is_favorite(it.key))
        self.d_name.setText(it.name)

        self.meta_source.setText(BADGE.get(it.source, it.source.title()))
        self.meta_source.setVisible(True)
        self.meta_category.setText(it.category or "")
        self.meta_category.setVisible(bool(it.category))
        place_tag = wp.PLACE_TAG.get(_design_place(it), "")
        self.meta_place.setText(place_tag)
        self.meta_place.setVisible(bool(place_tag))
        self.scale_bar.setVisible(_design_scalable(it))

        self._fill_facts(it)
        self.d_text.setText(it.description[:400])
        self.page_btn.setEnabled(bool(it.page))
        self.remove_btn.setEnabled(it.source in ("mine", "files")
                                   or (it.source == "polyhaven" and self._is_downloaded(it)))

        self.d_picture.setGraphicsEffect(None)
        self.d_picture.setPixmap(placeholder(it, 210, dark=self._studio_palette.dark))
        sync = [True]
        self.host._wh_picture(it, lambda pm, key=it.key, s=sync: self._detail_picture(key, pm, s[0]), big=True)
        sync[0] = False

    def _detail_picture(self, key, pm, immediate: bool = False):
        cur = getattr(self, "_current", None)
        if cur is None or cur.key != key or pm is None or pm.isNull():
            return
        if self.preview_stage._orbit_active:
            return
        dpr = pm.devicePixelRatio() or 1.0
        target = int(218 * dpr)
        if pm.width() > target or pm.height() > target:
            pm = pm.scaled(QtCore.QSize(target, target), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            pm.setDevicePixelRatio(dpr)
        self.d_picture.setPixmap(pm)
        if not immediate and motion.enabled() and self.isVisible():
            effect = QtWidgets.QGraphicsOpacityEffect(self.d_picture)
            effect.setOpacity(0.22)
            self.d_picture.setGraphicsEffect(effect)

            def clean():
                if self.d_picture.graphicsEffect() is effect:
                    self.d_picture.setGraphicsEffect(None)

            motion.animate(effect, b"opacity", 1.0, ms=170, curve=motion.SMOOTH, start=0.22, done=clean)

    def current(self):
        return getattr(self, "_current", None)

    def _place_item(self, it: wh.Item) -> None:
        if it is None:
            return
        self._prefs.record_recent(it.key)
        scale = self._design_scale if (it.source == "designs" and it is self.current()) else 1.0
        ok = self.host.use_warehouse_item(it)
        if ok and it.source == "designs" and abs(scale - 1.0) > 1e-6:
            panel = getattr(self.host, "designs_panel", None)
            if panel is not None and hasattr(panel, "set_scale"):
                panel.set_scale(scale)

    def _place_current(self):
        it = self.current()
        if it is not None:
            self._place_item(it)

    def _open_page(self):
        it = self.current()
        if it is not None and it.page:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl(it.page))

    def _remove_current(self):
        it = self.current()
        if it is not None:
            self.host.remove_warehouse_item(it)
