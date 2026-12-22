"""Interactive 3D Property Showcase Cards, Offline Gallery, Editor Dialog, and MainWindow mixin.

100% offline & deterministic (zero AI): pairs live building geometry metrics with
optional developer-authored unit schedules, local photos, and floor plans stored
inside ``prj.extra_doc["showcase"]``.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import showcase as sc

_OFFSCREEN_FONTS_LOADED = False
_IMAGE_FILTER = "Images (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff);;All Files (*)"


def _ensure_ui_font(widget: QtWidgets.QWidget) -> None:
    """Register a clean TrueType UI font when Qt runs offscreen without platform fonts."""
    global _OFFSCREEN_FONTS_LOADED
    app = QtWidgets.QApplication.instance()
    if app is None:
        return
    if app.platformName().lower() == "offscreen" and not _OFFSCREEN_FONTS_LOADED:
        _OFFSCREEN_FONTS_LOADED = True
        for fpath in (
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ):
            if Path(fpath).exists():
                QtGui.QFontDatabase.addApplicationFont(fpath)
        fams = QtGui.QFontDatabase.families()
        for preferred in ("Segoe UI", "Arial", "DejaVu Sans"):
            if preferred in fams:
                app.setFont(QtGui.QFont(preferred, 9))
                break
    fams = QtGui.QFontDatabase.families()
    for preferred in ("Segoe UI", "Arial", "DejaVu Sans"):
        if preferred in fams:
            widget.setFont(QtGui.QFont(preferred, 9))
            break


def _palette_colors(theme_name: str | None = None) -> dict[str, str]:
    """Read SketchMapper theme colours with a clean fallback palette."""
    try:
        from . import theme as th

        pal = th.palette(theme_name)
        if isinstance(pal, dict) and "bg" in pal:
            return pal
    except Exception:
        pass
    if theme_name == "dark":
        return {
            "bg": "#16181d",
            "panel": "#1c1f26",
            "line": "#2c313a",
            "text": "#e4e6ea",
            "muted": "#8b919a",
            "accent": "#378ADD",
            "accent_hover": "#4a97e6",
            "accent_soft": "#2d3d55",
            "accent_text": "#9cc6f0",
            "field": "#22262e",
            "on_accent": "#ffffff",
        }
    return {
        "bg": "#ffffff",
        "panel": "#f8faf9",
        "line": "#d3dcd7",
        "text": "#202b26",
        "muted": "#606e67",
        "accent": "#185FA5",
        "accent_hover": "#134d86",
        "accent_soft": "#E6F1FB",
        "accent_text": "#0C447C",
        "field": "#ffffff",
        "on_accent": "#ffffff",
    }


def _status_colors(status: str, dark: bool) -> tuple[str, str, str]:
    """Return ``(bg, text, border)`` hex/rgba strings for a property/unit status pill."""
    s = (status or "").strip().lower()
    if "avail" in s:
        if dark:
            return ("rgba(16, 185, 129, 44)", "#6ee7b7", "rgba(52, 211, 153, 110)")
        return ("#e6f7ef", "#047857", "#a7e3c5")
    if "reserv" in s or "construct" in s or "progress" in s or "soon" in s:
        if dark:
            return ("rgba(245, 158, 11, 44)", "#fcd34d", "rgba(251, 191, 36, 110)")
        return ("#fef5e3", "#b45309", "#f6d38b")
    if "sold" in s or "closed" in s or "unavail" in s:
        if dark:
            return ("rgba(239, 68, 68, 42)", "#fca5a5", "rgba(248, 113, 113, 105)")
        return ("#fdeaea", "#b91c1c", "#f3b7b7")
    # Concept / other
    if dark:
        return ("rgba(148, 163, 184, 40)", "#cbd5e1", "rgba(148, 163, 184, 100)")
    return ("#eef2f6", "#475569", "#cbd5e1")


def _media_qpixmap(item: sc.MediaItem) -> QtGui.QPixmap:
    """Decode *item* into a Qt ``QPixmap`` (returns null pixmap on invalid data)."""
    pix = QtGui.QPixmap()
    raw = sc.media_item_bytes(item)
    if raw:
        pix.loadFromData(raw)
    return pix


def _rounded_fit_pixmap(
    src: QtGui.QPixmap,
    width: int,
    height: int,
    radius: float = 10.0,
    bg_color: str = "#111622",
    crop: bool = False,
) -> QtGui.QPixmap:
    """Render *src* into a crisp rounded ``width x height`` QPixmap (aspect-fit by default)."""
    out = QtGui.QPixmap(width, height)
    out.fill(Qt.transparent)
    painter = QtGui.QPainter(out)
    painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
    painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, True)

    path = QtGui.QPainterPath()
    path.addRoundedRect(QtCore.QRectF(0.0, 0.0, float(width), float(height)), radius, radius)
    painter.setClipPath(path)
    painter.fillRect(0, 0, width, height, QtGui.QColor(bg_color))

    if not src.isNull():
        mode = Qt.KeepAspectRatioByExpanding if crop else Qt.KeepAspectRatio
        scaled = src.scaled(width, height, mode, Qt.SmoothTransformation)
        dx = (width - scaled.width()) // 2
        dy = (height - scaled.height()) // 2
        painter.drawPixmap(dx, dy, scaled)

    painter.end()
    return out


# ==============================================================================
# ShowcaseCardOverlay — Sleek Frosted-Glass Floating 3D Property Card
# ==============================================================================
class ShowcaseCardOverlay(QtWidgets.QFrame):
    """Floating architectural property card displayed over the 3D Present view."""

    closeRequested = QtCore.Signal()
    editRequested = QtCore.Signal(int)
    prevBuildingRequested = QtCore.Signal()
    nextBuildingRequested = QtCore.Signal()

    PREVIEW_W = 328
    PREVIEW_H = 185
    THUMB_W = 54
    THUMB_H = 34

    def __init__(self, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("ShowcaseCard")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setMinimumWidth(320)
        self.setMaximumWidth(400)

        self._bid: int = 0
        self._card: sc.BuildingCard | None = None
        self._metrics: dict[str, Any] = {}
        self._media_pixmaps: list[QtGui.QPixmap] = []
        self._media_index: int = 0
        self._theme_name: str = "dark"
        self.thumb_buttons: list[QtWidgets.QToolButton] = []

        _ensure_ui_font(self)
        self._build_ui()
        self.retint("dark")

    def sizeHint(self) -> QtCore.QSize:
        sh = super().sizeHint()
        w = max(320, min(400, max(360, sh.width())))
        return QtCore.QSize(w, sh.height())

    # ------------------------------------------------------------------ UI construction
    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(11)

        # ---- Header: Title + Edit/Close buttons + Subtitle/Year/Status pill ----
        head_top = QtWidgets.QHBoxLayout()
        head_top.setSpacing(8)

        self.title_label = QtWidgets.QLabel("Building")
        self.title_label.setObjectName("ShowcaseTitle")
        self.title_label.setWordWrap(True)
        head_top.addWidget(self.title_label, 1)

        self.edit_btn = QtWidgets.QToolButton()
        self.edit_btn.setObjectName("ShowcaseEditBtn")
        self.edit_btn.setText("Edit…")
        self.edit_btn.setCursor(Qt.PointingHandCursor)
        self.edit_btn.setToolTip("Edit property card, units, photos and floor plans")
        self.edit_btn.clicked.connect(lambda: self.editRequested.emit(self._bid))
        head_top.addWidget(self.edit_btn, 0, Qt.AlignTop)

        self.close_btn = QtWidgets.QToolButton()
        self.close_btn.setObjectName("ShowcaseCloseBtn")
        self.close_btn.setText("×")
        self.close_btn.setFixedSize(26, 26)
        self.close_btn.setCursor(Qt.PointingHandCursor)
        self.close_btn.setToolTip("Close property card")
        self.close_btn.clicked.connect(self.closeRequested.emit)
        head_top.addWidget(self.close_btn, 0, Qt.AlignTop)
        root.addLayout(head_top)

        head_sub = QtWidgets.QHBoxLayout()
        head_sub.setSpacing(8)
        self.subtitle_label = QtWidgets.QLabel("")
        self.subtitle_label.setObjectName("ShowcaseSubtitle")
        self.subtitle_label.setWordWrap(True)
        head_sub.addWidget(self.subtitle_label, 1)

        self.status_pill = QtWidgets.QLabel("Available")
        self.status_pill.setObjectName("ShowcaseStatusPill")
        self.status_pill.setAlignment(Qt.AlignCenter)
        head_sub.addWidget(self.status_pill, 0, Qt.AlignVCenter)
        root.addLayout(head_sub)

        # ---- Live Metrics Strip (3 architectural mini-cards) ----
        self.metrics_frame = QtWidgets.QFrame()
        self.metrics_frame.setObjectName("ShowcaseMetricsRow")
        m_lay = QtWidgets.QHBoxLayout(self.metrics_frame)
        m_lay.setContentsMargins(0, 0, 0, 0)
        m_lay.setSpacing(8)

        self.metric_height_val, tile_h = self._make_metric_tile("HEIGHT", "—")
        self.metric_area_val, tile_a = self._make_metric_tile("FOOTPRINT", "—")
        self.metric_floors_val, tile_f = self._make_metric_tile("FLOORS", "—")
        m_lay.addWidget(tile_h, 1)
        m_lay.addWidget(tile_a, 1)
        m_lay.addWidget(tile_f, 1)
        root.addWidget(self.metrics_frame)

        # ---- Media Gallery (photos & floor plans) ----
        self.gallery_frame = QtWidgets.QFrame()
        self.gallery_frame.setObjectName("ShowcaseGallery")
        g_lay = QtWidgets.QVBoxLayout(self.gallery_frame)
        g_lay.setContentsMargins(0, 0, 0, 0)
        g_lay.setSpacing(7)

        self.media_preview = QtWidgets.QLabel()
        self.media_preview.setObjectName("ShowcaseMediaPreview")
        self.media_preview.setFixedSize(self.PREVIEW_W, self.PREVIEW_H)
        self.media_preview.setAlignment(Qt.AlignCenter)

        # Overlay badges inside preview corners
        ov_grid = QtWidgets.QGridLayout(self.media_preview)
        ov_grid.setContentsMargins(9, 8, 9, 8)
        self.media_kind_badge = QtWidgets.QLabel("Photo")
        self.media_kind_badge.setObjectName("ShowcaseKindBadge")
        self.media_counter_label = QtWidgets.QLabel("01 / 01")
        self.media_counter_label.setObjectName("ShowcaseCounterBadge")
        ov_grid.addWidget(self.media_kind_badge, 0, 0, Qt.AlignLeft | Qt.AlignTop)
        ov_grid.addWidget(self.media_counter_label, 0, 1, Qt.AlignRight | Qt.AlignTop)
        ov_grid.setRowStretch(1, 1)
        g_lay.addWidget(self.media_preview, 0, Qt.AlignHCenter)

        # Prev / Caption / Next row
        nav_row = QtWidgets.QHBoxLayout()
        nav_row.setSpacing(6)
        self.prev_media_btn = QtWidgets.QToolButton()
        self.prev_media_btn.setObjectName("ShowcaseMediaNavBtn")
        self.prev_media_btn.setText("‹")
        self.prev_media_btn.setFixedSize(26, 24)
        self.prev_media_btn.setCursor(Qt.PointingHandCursor)
        self.prev_media_btn.clicked.connect(self.prev_media)

        self.media_caption_label = QtWidgets.QLabel("")
        self.media_caption_label.setObjectName("ShowcaseMediaCaption")
        self.media_caption_label.setAlignment(Qt.AlignCenter)

        self.next_media_btn = QtWidgets.QToolButton()
        self.next_media_btn.setObjectName("ShowcaseMediaNavBtn")
        self.next_media_btn.setText("›")
        self.next_media_btn.setFixedSize(26, 24)
        self.next_media_btn.setCursor(Qt.PointingHandCursor)
        self.next_media_btn.clicked.connect(self.next_media)

        nav_row.addWidget(self.prev_media_btn)
        nav_row.addWidget(self.media_caption_label, 1)
        nav_row.addWidget(self.next_media_btn)
        g_lay.addLayout(nav_row)

        # Clickable thumbnail strip
        self.thumb_strip = QtWidgets.QWidget()
        self.thumb_strip.setObjectName("ShowcaseThumbStrip")
        self._thumb_lay = QtWidgets.QHBoxLayout(self.thumb_strip)
        self._thumb_lay.setContentsMargins(0, 0, 0, 0)
        self._thumb_lay.setSpacing(6)
        self._thumb_lay.addStretch(1)
        g_lay.addWidget(self.thumb_strip)
        root.addWidget(self.gallery_frame)

        # Empty-media discovery button
        self.add_media_btn = QtWidgets.QPushButton("＋ Add photos / floor plan…")
        self.add_media_btn.setObjectName("ShowcaseAddMediaBtn")
        self.add_media_btn.setCursor(Qt.PointingHandCursor)
        self.add_media_btn.clicked.connect(lambda: self.editRequested.emit(self._bid))
        root.addWidget(self.add_media_btn)

        # ---- Units List ----
        self.units_container = QtWidgets.QFrame()
        self.units_container.setObjectName("ShowcaseUnitsBox")
        u_lay = QtWidgets.QVBoxLayout(self.units_container)
        u_lay.setContentsMargins(0, 0, 0, 0)
        u_lay.setSpacing(5)
        self._units_header = QtWidgets.QLabel("UNITS & PRICING")
        self._units_header.setObjectName("ShowcaseSectionLabel")
        u_lay.addWidget(self._units_header)
        self._units_rows_lay = QtWidgets.QVBoxLayout()
        self._units_rows_lay.setContentsMargins(0, 0, 0, 0)
        self._units_rows_lay.setSpacing(5)
        u_lay.addLayout(self._units_rows_lay)
        root.addWidget(self.units_container)

        # ---- Description ----
        self.description_label = QtWidgets.QLabel("")
        self.description_label.setObjectName("ShowcaseDescription")
        self.description_label.setWordWrap(True)
        root.addWidget(self.description_label)

        # ---- Footer Building Tour Navigation ----
        foot_sep = QtWidgets.QFrame()
        foot_sep.setObjectName("ShowcaseDivider")
        foot_sep.setFrameShape(QtWidgets.QFrame.HLine)
        foot_sep.setFixedHeight(1)
        root.addWidget(foot_sep)

        foot = QtWidgets.QHBoxLayout()
        foot.setSpacing(8)
        self.prev_bldg_btn = QtWidgets.QToolButton()
        self.prev_bldg_btn.setObjectName("ShowcaseTourBtn")
        self.prev_bldg_btn.setText("‹ Prev")
        self.prev_bldg_btn.setCursor(Qt.PointingHandCursor)
        self.prev_bldg_btn.setToolTip("Fly to previous building")
        self.prev_bldg_btn.clicked.connect(self.prevBuildingRequested.emit)

        self.next_bldg_btn = QtWidgets.QToolButton()
        self.next_bldg_btn.setObjectName("ShowcaseTourBtn")
        self.next_bldg_btn.setText("Next ›")
        self.next_bldg_btn.setCursor(Qt.PointingHandCursor)
        self.next_bldg_btn.setToolTip("Fly to next building")
        self.next_bldg_btn.clicked.connect(self.nextBuildingRequested.emit)

        foot.addWidget(self.prev_bldg_btn)
        foot.addStretch(1)
        foot.addWidget(self.next_bldg_btn)
        root.addLayout(foot)

        self.gallery_frame.hide()
        self.units_container.hide()
        self.description_label.hide()

    def _make_metric_tile(self, caption: str, initial: str) -> tuple[QtWidgets.QLabel, QtWidgets.QFrame]:
        tile = QtWidgets.QFrame()
        tile.setObjectName("ShowcaseMetricTile")
        lay = QtWidgets.QVBoxLayout(tile)
        lay.setContentsMargins(10, 7, 10, 7)
        lay.setSpacing(2)
        cap = QtWidgets.QLabel(caption)
        cap.setObjectName("ShowcaseMetricCaption")
        val = QtWidgets.QLabel(initial)
        val.setObjectName("ShowcaseMetricValue")
        lay.addWidget(cap)
        lay.addWidget(val)
        return val, tile

    # ------------------------------------------------------------------ Public API
    def set_card(self, card: sc.BuildingCard, metrics: dict[str, Any] | None = None) -> None:
        """Populate the card UI from *card* and optional live *metrics*."""
        self._card = card
        self._bid = int(card.bid)
        self._metrics = dict(metrics or {})

        self.title_label.setText(card.title or f"Building #{self._bid}")

        # Subtitle line combines year + subtitle gracefully
        parts = [p for p in ((card.year or "").strip(), (card.subtitle or "").strip()) if p]
        sub_text = " · ".join(parts)
        self.subtitle_label.setText(sub_text)
        self.subtitle_label.setVisible(bool(sub_text))

        self.status_pill.setText(card.status or "Available")
        self._apply_status_style(self.status_pill, card.status or "Available")

        # Live metrics strip
        h_m = float(self._metrics.get("height_m", 0.0) or 0.0)
        area_m2 = float(self._metrics.get("footprint_m2", 0.0) or 0.0)
        area_sqft = float(self._metrics.get("footprint_sqft", area_m2 * sc.SQM_TO_SQFT) or 0.0)
        floors = int(self._metrics.get("est_floors", 0) or 0)
        gfa = float(self._metrics.get("gross_floor_m2", 0.0) or 0.0)

        self.metric_height_val.setText(f"{h_m:.1f} m" if h_m > 0 else "—")
        self.metric_area_val.setText(f"{area_m2:,.0f} m²" if area_m2 > 0 else "—")
        self.metric_area_val.setToolTip(
            f"{area_m2:,.1f} m² ({area_sqft:,.0f} ft²)\nEst. GFA: {gfa:,.0f} m²"
            if area_m2 > 0
            else ""
        )
        self.metric_floors_val.setText(f"~{floors} fl" if floors > 0 else "—")

        # Rebuild units list
        self._rebuild_units(card.units)

        # Rebuild media gallery
        self._rebuild_gallery(card.media)

        # Description
        desc = (card.description or "").strip()
        self.description_label.setText(desc)
        self.description_label.setVisible(bool(desc))

        self.adjustSize()

    def _rebuild_units(self, units: list[sc.UnitSpec]) -> None:
        while self._units_rows_lay.count():
            item = self._units_rows_lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()

        if not units:
            self.units_container.hide()
            return

        dark = self._theme_name in ("dark", "contrast")
        for u in units:
            row = QtWidgets.QFrame()
            row.setObjectName("ShowcaseUnitRow")
            rl = QtWidgets.QHBoxLayout(row)
            rl.setContentsMargins(10, 6, 10, 6)
            rl.setSpacing(8)

            lbl = QtWidgets.QLabel(u.label or "Unit")
            lbl.setObjectName("ShowcaseUnitLabel")
            rl.addWidget(lbl)

            if u.area_text:
                area = QtWidgets.QLabel(u.area_text)
                area.setObjectName("ShowcaseUnitArea")
                rl.addWidget(area)

            rl.addStretch(1)

            if u.price_text:
                price = QtWidgets.QLabel(u.price_text)
                price.setObjectName("ShowcaseUnitPrice")
                rl.addWidget(price)

            st_lbl = QtWidgets.QLabel(u.status or "Available")
            st_lbl.setObjectName("ShowcaseUnitStatus")
            bg, fg, bd = _status_colors(u.status or "Available", dark)
            st_lbl.setStyleSheet(
                f"QLabel#ShowcaseUnitStatus {{ background: {bg}; color: {fg}; "
                f"border: 1px solid {bd}; border-radius: 7px; padding: 1px 6px; "
                f"font-size: 10px; font-weight: 600; }}"
            )
            rl.addWidget(st_lbl)
            self._units_rows_lay.addWidget(row)

        self.units_container.show()

    def _rebuild_gallery(self, media: list[sc.MediaItem]) -> None:
        self._media_pixmaps = [_media_qpixmap(m) for m in media]
        self._media_index = 0

        for btn in self.thumb_buttons:
            btn.hide()
            btn.setParent(None)
            btn.deleteLater()
        self.thumb_buttons.clear()
        while self._thumb_lay.count():
            item = self._thumb_lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()

        if not media:
            self.gallery_frame.hide()
            self.add_media_btn.show()
            return

        self.add_media_btn.hide()
        self.gallery_frame.show()

        bg = "#10141f" if self._theme_name in ("dark", "contrast") else "#e8edf3"
        for i, pix in enumerate(self._media_pixmaps):
            btn = QtWidgets.QToolButton()
            btn.setObjectName("ShowcaseThumbBtn")
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setFixedSize(self.THUMB_W + 4, self.THUMB_H + 4)
            btn.setIconSize(QtCore.QSize(self.THUMB_W, self.THUMB_H))
            thumb_pix = _rounded_fit_pixmap(pix, self.THUMB_W, self.THUMB_H, radius=6.0, bg_color=bg, crop=True)
            btn.setIcon(QtGui.QIcon(thumb_pix))
            btn.setToolTip(media[i].title or f"Image {i + 1}")
            btn.clicked.connect(lambda _checked=False, idx=i: self.select_media(idx))
            self.thumb_buttons.append(btn)
            self._thumb_lay.addWidget(btn)
        self._thumb_lay.addStretch(1)

        multi = len(media) > 1
        self.prev_media_btn.setEnabled(multi)
        self.next_media_btn.setEnabled(multi)
        self.thumb_strip.setVisible(len(media) >= 1)
        self.select_media(0)

    def select_media(self, index: int) -> None:
        """Select media item *index* (clamped/wrapped safely) and refresh preview & thumbnails."""
        if not self._card or not self._card.media:
            self._media_index = 0
            return
        n = len(self._card.media)
        idx = int(index) % n
        self._media_index = idx
        item = self._card.media[idx]
        pix = self._media_pixmaps[idx] if idx < len(self._media_pixmaps) else QtGui.QPixmap()

        bg = "#0f1420" if self._theme_name in ("dark", "contrast") else "#e9eef5"
        fitted = _rounded_fit_pixmap(
            pix,
            self.PREVIEW_W,
            self.PREVIEW_H,
            radius=10.0,
            bg_color=bg,
            crop=False,
        )
        self.media_preview.setPixmap(fitted)

        is_fp = item.kind == "floorplan"
        self.media_kind_badge.setText("Floor Plan" if is_fp else "Photo")
        self.media_kind_badge.setProperty("kind", "floorplan" if is_fp else "photo")
        self.media_kind_badge.style().unpolish(self.media_kind_badge)
        self.media_kind_badge.style().polish(self.media_kind_badge)

        self.media_counter_label.setText(f"{idx + 1:02d} / {n:02d}")
        self.media_caption_label.setText(item.title or ("Floor Plan" if is_fp else "Photo"))

        for i, btn in enumerate(self.thumb_buttons):
            btn.blockSignals(True)
            btn.setChecked(i == idx)
            btn.blockSignals(False)

    def next_media(self) -> None:
        if self._card and self._card.media:
            self.select_media(self._media_index + 1)

    def prev_media(self) -> None:
        if self._card and self._card.media:
            self.select_media(self._media_index - 1)

    def current_media_index(self) -> int:
        return int(self._media_index)

    def _apply_status_style(self, label: QtWidgets.QLabel, status: str) -> None:
        dark = self._theme_name in ("dark", "contrast")
        bg, fg, bd = _status_colors(status, dark)
        label.setStyleSheet(
            f"QLabel#ShowcaseStatusPill {{ background: {bg}; color: {fg}; "
            f"border: 1px solid {bd}; border-radius: 10px; padding: 2px 9px; "
            f"font-size: 11px; font-weight: 600; }}"
        )

    def retint(self, theme_name: str) -> None:
        """Restyle the floating frosted-glass card for ``dark``, ``light``, or ``contrast``."""
        self._theme_name = theme_name if theme_name in ("light", "dark", "contrast") else "dark"
        dark = self._theme_name in ("dark", "contrast")

        if self._theme_name == "contrast":
            card_bg = "#000000"
            card_border = "#ffffff"
            tile_bg = "#111111"
            tile_border = "#ffffff"
            text = "#ffffff"
            muted = "#e0e0e0"
            accent = "#ffd400"
            btn_bg = "#1a1a1a"
            btn_hover = "#333333"
            divider = "#ffffff"
        elif dark:
            card_bg = "rgba(18, 22, 32, 232)"
            card_border = "rgba(255, 255, 255, 36)"
            tile_bg = "rgba(255, 255, 255, 16)"
            tile_border = "rgba(255, 255, 255, 24)"
            text = "#f1f5f9"
            muted = "#94a3b8"
            accent = "#60a5fa"
            btn_bg = "rgba(255, 255, 255, 18)"
            btn_hover = "rgba(255, 255, 255, 34)"
            divider = "rgba(255, 255, 255, 24)"
        else:
            card_bg = "rgba(252, 253, 255, 238)"
            card_border = "rgba(15, 23, 42, 30)"
            tile_bg = "rgba(15, 23, 42, 10)"
            tile_border = "rgba(15, 23, 42, 20)"
            text = "#0f172a"
            muted = "#475569"
            accent = "#185FA5"
            btn_bg = "rgba(15, 23, 42, 12)"
            btn_hover = "rgba(15, 23, 42, 24)"
            divider = "rgba(15, 23, 42, 22)"

        self.setStyleSheet(
            f"""
            QFrame#ShowcaseCard {{
                background: {card_bg};
                border: 1px solid {card_border};
                border-radius: 16px;
            }}
            QLabel#ShowcaseTitle {{
                color: {text};
                font-size: 16px;
                font-weight: 700;
                background: transparent;
            }}
            QLabel#ShowcaseSubtitle {{
                color: {muted};
                font-size: 11.5px;
                background: transparent;
            }}
            QToolButton#ShowcaseEditBtn, QToolButton#ShowcaseCloseBtn,
            QToolButton#ShowcaseMediaNavBtn, QToolButton#ShowcaseTourBtn {{
                background: {btn_bg};
                color: {text};
                border: 1px solid {tile_border};
                border-radius: 8px;
                padding: 3px 9px;
                font-size: 11.5px;
                font-weight: 600;
            }}
            QToolButton#ShowcaseCloseBtn {{
                padding: 0px;
                font-size: 15px;
                border-radius: 13px;
            }}
            QToolButton#ShowcaseMediaNavBtn {{
                padding: 0px;
                font-size: 14px;
                border-radius: 7px;
            }}
            QToolButton#ShowcaseEditBtn:hover, QToolButton#ShowcaseCloseBtn:hover,
            QToolButton#ShowcaseMediaNavBtn:hover, QToolButton#ShowcaseTourBtn:hover {{
                background: {btn_hover};
            }}
            QFrame#ShowcaseMetricTile {{
                background: {tile_bg};
                border: 1px solid {tile_border};
                border-radius: 10px;
            }}
            QLabel#ShowcaseMetricCaption {{
                color: {muted};
                font-size: 9.5px;
                font-weight: 700;
                letter-spacing: 0.6px;
                background: transparent;
            }}
            QLabel#ShowcaseMetricValue {{
                color: {text};
                font-size: 13.5px;
                font-weight: 700;
                background: transparent;
            }}
            QLabel#ShowcaseSectionLabel {{
                color: {muted};
                font-size: 10px;
                font-weight: 700;
                letter-spacing: 0.7px;
                background: transparent;
                padding-top: 2px;
            }}
            QFrame#ShowcaseUnitRow {{
                background: {tile_bg};
                border: 1px solid {tile_border};
                border-radius: 9px;
            }}
            QLabel#ShowcaseUnitLabel {{
                color: {text};
                font-size: 12px;
                font-weight: 700;
                background: transparent;
            }}
            QLabel#ShowcaseUnitArea {{
                color: {muted};
                font-size: 11px;
                background: transparent;
            }}
            QLabel#ShowcaseUnitPrice {{
                color: {accent};
                font-size: 12px;
                font-weight: 700;
                background: transparent;
            }}
            QLabel#ShowcaseKindBadge {{
                background: rgba(15, 23, 42, 185);
                color: #f8fafc;
                border: 1px solid rgba(255, 255, 255, 55);
                border-radius: 8px;
                padding: 2px 8px;
                font-size: 10px;
                font-weight: 700;
            }}
            QLabel#ShowcaseKindBadge[kind="floorplan"] {{
                background: rgba(16, 112, 166, 210);
                color: #ffffff;
            }}
            QLabel#ShowcaseCounterBadge {{
                background: rgba(15, 23, 42, 185);
                color: #e2e8f0;
                border: 1px solid rgba(255, 255, 255, 45);
                border-radius: 8px;
                padding: 2px 8px;
                font-size: 10px;
                font-weight: 700;
            }}
            QLabel#ShowcaseMediaCaption {{
                color: {muted};
                font-size: 11px;
                font-weight: 600;
                background: transparent;
            }}
            QToolButton#ShowcaseThumbBtn {{
                background: transparent;
                border: 2px solid transparent;
                border-radius: 7px;
                padding: 0px;
            }}
            QToolButton#ShowcaseThumbBtn:checked {{
                border: 2px solid {accent};
            }}
            QPushButton#ShowcaseAddMediaBtn {{
                background: {tile_bg};
                color: {muted};
                border: 1px dashed {card_border};
                border-radius: 10px;
                padding: 8px 10px;
                font-size: 11.5px;
                font-weight: 600;
            }}
            QPushButton#ShowcaseAddMediaBtn:hover {{
                background: {btn_hover};
                color: {text};
            }}
            QLabel#ShowcaseDescription {{
                color: {muted};
                font-size: 11.5px;
                background: transparent;
            }}
            QFrame#ShowcaseDivider {{
                background: {divider};
                border: none;
            }}
            """
        )
        if self._card is not None:
            self._apply_status_style(self.status_pill, self._card.status or "Available")
            if self._card.units:
                self._rebuild_units(self._card.units)
            if self._card.media:
                self.select_media(self._media_index)


# ==============================================================================
# ShowcaseEditorDialog — Property Card, Unit Schedule & Offline Media Editor
# ==============================================================================
class ShowcaseEditorDialog(QtWidgets.QDialog):
    """Edit any building's 3D Property Showcase Card, unit schedule, and offline gallery."""

    def __init__(
        self,
        prj: Any,
        bid: int | None = None,
        parent: QtWidgets.QWidget | None = None,
    ):
        super().__init__(parent)
        self.project = prj
        self._current_bid: int | None = None
        self._media_items: list[sc.MediaItem] = []
        self._loading = False

        self.setWindowTitle("3D Property Showcase Cards & Gallery")
        self.setMinimumSize(860, 580)
        self.resize(940, 640)

        _ensure_ui_font(self)
        self._build_ui()
        self._apply_styles()
        self._populate_buildings(initial_bid=bid)

    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(12)

        # ---- Top Header + Building Picker ----
        top = QtWidgets.QHBoxLayout()
        top.setSpacing(10)

        title_col = QtWidgets.QVBoxLayout()
        title_col.setSpacing(2)
        h_lbl = QtWidgets.QLabel("Property Showcase Card Editor")
        h_lbl.setObjectName("editorTitle")
        s_lbl = QtWidgets.QLabel(
            "Configure interactive 3D Present cards, unit pricing tables, and offline photos or floor plans."
        )
        s_lbl.setObjectName("editorSubtitle")
        title_col.addWidget(h_lbl)
        title_col.addWidget(s_lbl)
        top.addLayout(title_col, 1)

        bldg_lbl = QtWidgets.QLabel("Building:")
        bldg_lbl.setObjectName("fieldLabel")
        self.building_combo = QtWidgets.QComboBox()
        self.building_combo.setMinimumWidth(220)
        self.building_combo.currentIndexChanged.connect(self._on_building_selected)
        top.addWidget(bldg_lbl)
        top.addWidget(self.building_combo)
        root.addLayout(top)

        # ---- Main Two-Column Body ----
        body = QtWidgets.QHBoxLayout()
        body.setSpacing(14)

        # Left column: Metadata + Units table
        left_card = QtWidgets.QFrame()
        left_card.setObjectName("editorCard")
        left_lay = QtWidgets.QVBoxLayout(left_card)
        left_lay.setContentsMargins(14, 12, 14, 12)
        left_lay.setSpacing(10)

        meta_head = QtWidgets.QHBoxLayout()
        meta_lbl = QtWidgets.QLabel("BUILDING DETAILS")
        meta_lbl.setObjectName("sectionLabel")
        self.metrics_summary_label = QtWidgets.QLabel("—")
        self.metrics_summary_label.setObjectName("metricsChip")
        meta_head.addWidget(meta_lbl)
        meta_head.addStretch(1)
        meta_head.addWidget(self.metrics_summary_label)
        left_lay.addLayout(meta_head)

        form = QtWidgets.QGridLayout()
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(8)

        self.title_edit = QtWidgets.QLineEdit()
        self.title_edit.setPlaceholderText("e.g. Emerald Bay Tower A")
        self.subtitle_edit = QtWidgets.QLineEdit()
        self.subtitle_edit.setPlaceholderText("e.g. Waterfront Luxury Residences")
        self.year_edit = QtWidgets.QLineEdit()
        self.year_edit.setPlaceholderText("e.g. 2026")
        self.year_edit.setMaximumWidth(110)

        self.status_combo = QtWidgets.QComboBox()
        self.status_combo.addItems(list(sc.VALID_STATUSES))

        self.currency_combo = QtWidgets.QComboBox()
        self.currency_combo.addItems(list(sc.VALID_CURRENCIES))
        self.currency_combo.setMaximumWidth(95)

        form.addWidget(QtWidgets.QLabel("Title"), 0, 0)
        form.addWidget(self.title_edit, 0, 1, 1, 5)
        form.addWidget(QtWidgets.QLabel("Subtitle"), 1, 0)
        form.addWidget(self.subtitle_edit, 1, 1, 1, 5)
        form.addWidget(QtWidgets.QLabel("Year"), 2, 0)
        form.addWidget(self.year_edit, 2, 1)
        form.addWidget(QtWidgets.QLabel("Status"), 2, 2)
        form.addWidget(self.status_combo, 2, 3)
        form.addWidget(QtWidgets.QLabel("Currency"), 2, 4)
        form.addWidget(self.currency_combo, 2, 5)
        left_lay.addLayout(form)

        desc_lbl = QtWidgets.QLabel("Description")
        desc_lbl.setObjectName("fieldLabel")
        self.description_edit = QtWidgets.QPlainTextEdit()
        self.description_edit.setPlaceholderText("Short architectural highlight or sales summary…")
        self.description_edit.setFixedHeight(66)
        left_lay.addWidget(desc_lbl)
        left_lay.addWidget(self.description_edit)

        # Units section
        units_head = QtWidgets.QHBoxLayout()
        units_lbl = QtWidgets.QLabel("UNITS & PRICING")
        units_lbl.setObjectName("sectionLabel")
        units_head.addWidget(units_lbl)
        units_head.addStretch(1)

        self.add_unit_btn = QtWidgets.QPushButton("+ Add Unit")
        self.add_unit_btn.clicked.connect(lambda: self.add_unit_row("", "", "", "Available"))
        self.remove_unit_btn = QtWidgets.QPushButton("Remove")
        self.remove_unit_btn.clicked.connect(self._remove_selected_unit)
        self.sample_units_btn = QtWidgets.QPushButton("+ Sample Units")
        self.sample_units_btn.clicked.connect(self._insert_sample_units)
        for b in (self.add_unit_btn, self.remove_unit_btn, self.sample_units_btn):
            b.setObjectName("smallBtn")
            units_head.addWidget(b)
        left_lay.addLayout(units_head)

        self.units_table = QtWidgets.QTableWidget(0, 4)
        self.units_table.setHorizontalHeaderLabels(["Unit", "Area", "Price", "Status"])
        self.units_table.horizontalHeader().setStretchLastSection(True)
        self.units_table.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeToContents)
        self.units_table.horizontalHeader().setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeToContents)
        self.units_table.horizontalHeader().setSectionResizeMode(2, QtWidgets.QHeaderView.Stretch)
        self.units_table.verticalHeader().setVisible(False)
        self.units_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.units_table.setAlternatingRowColors(True)
        left_lay.addWidget(self.units_table, 1)

        body.addWidget(left_card, 3)

        # Right column: Offline Photo & Floor Plan Gallery
        right_card = QtWidgets.QFrame()
        right_card.setObjectName("editorCard")
        right_lay = QtWidgets.QVBoxLayout(right_card)
        right_lay.setContentsMargins(14, 12, 14, 12)
        right_lay.setSpacing(10)

        media_head = QtWidgets.QHBoxLayout()
        media_lbl = QtWidgets.QLabel("OFFLINE PHOTOS & FLOOR PLANS")
        media_lbl.setObjectName("sectionLabel")
        self.media_count_chip = QtWidgets.QLabel("0 items")
        self.media_count_chip.setObjectName("metricsChip")
        media_head.addWidget(media_lbl)
        media_head.addStretch(1)
        media_head.addWidget(self.media_count_chip)
        right_lay.addLayout(media_head)

        self.preview_label = QtWidgets.QLabel("No photo or floor plan selected")
        self.preview_label.setObjectName("editorPreview")
        self.preview_label.setFixedHeight(190)
        self.preview_label.setAlignment(Qt.AlignCenter)
        right_lay.addWidget(self.preview_label)

        title_row = QtWidgets.QHBoxLayout()
        title_row.setSpacing(6)
        title_row.addWidget(QtWidgets.QLabel("Caption:"))
        self.media_title_edit = QtWidgets.QLineEdit()
        self.media_title_edit.setPlaceholderText("Image caption…")
        self.media_title_edit.textEdited.connect(self._on_media_title_edited)
        title_row.addWidget(self.media_title_edit, 1)
        right_lay.addLayout(title_row)

        self.media_list = QtWidgets.QListWidget()
        self.media_list.setObjectName("editorMediaList")
        self.media_list.currentRowChanged.connect(self._on_media_selected)
        right_lay.addWidget(self.media_list, 1)

        media_btns = QtWidgets.QHBoxLayout()
        media_btns.setSpacing(6)
        self.add_photo_btn = QtWidgets.QPushButton("Add Photo…")
        self.add_photo_btn.clicked.connect(lambda: self._browse_and_add_media("photo"))
        self.add_floorplan_btn = QtWidgets.QPushButton("Add Floor Plan…")
        self.add_floorplan_btn.clicked.connect(lambda: self._browse_and_add_media("floorplan"))
        self.remove_media_btn = QtWidgets.QPushButton("Remove")
        self.remove_media_btn.clicked.connect(self._remove_selected_media)
        for b in (self.add_photo_btn, self.add_floorplan_btn, self.remove_media_btn):
            b.setObjectName("smallBtn")
            media_btns.addWidget(b)
        right_lay.addLayout(media_btns)

        body.addWidget(right_card, 2)
        root.addLayout(body, 1)

        # ---- Bottom Action Bar ----
        foot = QtWidgets.QHBoxLayout()
        foot.setSpacing(8)
        self.clear_btn = QtWidgets.QPushButton("Clear Card")
        self.clear_btn.setObjectName("dangerBtn")
        self.clear_btn.clicked.connect(self._on_clear_card)
        foot.addWidget(self.clear_btn)
        foot.addStretch(1)

        self.cancel_btn = QtWidgets.QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.reject)
        self.save_btn = QtWidgets.QPushButton("Save Showcase Card")
        self.save_btn.setObjectName("primaryBtn")
        self.save_btn.setDefault(True)
        self.save_btn.clicked.connect(self._on_save)
        foot.addWidget(self.cancel_btn)
        foot.addWidget(self.save_btn)
        root.addLayout(foot)

    def _apply_styles(self) -> None:
        p = _palette_colors()
        self.setStyleSheet(
            f"""
            QDialog {{
                background: {p['bg']};
                color: {p['text']};
            }}
            QLabel#editorTitle {{
                font-size: 16px;
                font-weight: 700;
                color: {p['text']};
            }}
            QLabel#editorSubtitle {{
                font-size: 11.5px;
                color: {p['muted']};
            }}
            QLabel#sectionLabel {{
                font-size: 10.5px;
                font-weight: 700;
                letter-spacing: 0.6px;
                color: {p['muted']};
            }}
            QLabel#fieldLabel {{
                font-size: 11.5px;
                font-weight: 600;
                color: {p['text']};
            }}
            QLabel#metricsChip {{
                background: {p['accent_soft']};
                color: {p['accent_text']};
                border-radius: 9px;
                padding: 2px 9px;
                font-size: 11px;
                font-weight: 600;
            }}
            QFrame#editorCard {{
                background: {p['panel']};
                border: 1px solid {p['line']};
                border-radius: 12px;
            }}
            QLabel#editorPreview {{
                background: {p['field']};
                border: 1px solid {p['line']};
                border-radius: 10px;
                color: {p['muted']};
                font-size: 11.5px;
            }}
            QLineEdit, QComboBox, QPlainTextEdit, QTableWidget, QListWidget {{
                background: {p['field']};
                color: {p['text']};
                border: 1px solid {p['line']};
                border-radius: 7px;
                padding: 4px 7px;
            }}
            QPushButton {{
                background: {p['panel']};
                color: {p['text']};
                border: 1px solid {p['line']};
                border-radius: 8px;
                padding: 6px 12px;
                font-weight: 600;
            }}
            QPushButton#smallBtn {{
                padding: 4px 9px;
                font-size: 11.5px;
            }}
            QPushButton#primaryBtn {{
                background: {p['accent']};
                color: {p['on_accent']};
                border: 1px solid {p['accent']};
                padding: 7px 16px;
            }}
            QPushButton#primaryBtn:hover {{
                background: {p['accent_hover']};
            }}
            QPushButton#dangerBtn {{
                color: #b91c1c;
            }}
            """
        )

    # ------------------------------------------------------------------ Data binding
    def _populate_buildings(self, initial_bid: int | None = None) -> None:
        self._loading = True
        self.building_combo.clear()
        buildings = list(getattr(self.project, "buildings", ()) or ())
        target_idx = 0
        for i, b in enumerate(buildings):
            has_saved = sc.get_card(self.project, b.id) is not None
            label = (b.name or "").strip() or f"Building #{b.id}"
            prefix = "★ " if has_saved else ""
            self.building_combo.addItem(f"{prefix}{label} (#{b.id})", int(b.id))
            if initial_bid is not None and int(b.id) == int(initial_bid):
                target_idx = i
        self._loading = False

        has_bldgs = len(buildings) > 0
        self.save_btn.setEnabled(has_bldgs)
        self.clear_btn.setEnabled(has_bldgs)
        if has_bldgs:
            self.building_combo.setCurrentIndex(target_idx)
            self._load_building(int(self.building_combo.currentData()))

    def _on_building_selected(self, index: int) -> None:
        if self._loading or index < 0:
            return
        bid = self.building_combo.itemData(index)
        if bid is not None:
            self._load_building(int(bid))

    def _load_building(self, bid: int) -> None:
        self._current_bid = int(bid)
        card = sc.effective_card(self.project, bid)
        m = sc.building_metrics(self.project, bid)

        self.metrics_summary_label.setText(
            f"{m['height_m']:.1f} m · {m['footprint_m2']:,.0f} m² · ~{m['est_floors']} fl"
        )
        self.title_edit.setText(card.title)
        self.subtitle_edit.setText(card.subtitle)
        self.year_edit.setText(card.year)

        st_idx = self.status_combo.findText(card.status)
        self.status_combo.setCurrentIndex(st_idx if st_idx >= 0 else 0)
        cur_idx = self.currency_combo.findText(card.currency)
        self.currency_combo.setCurrentIndex(cur_idx if cur_idx >= 0 else 0)
        self.description_edit.setPlainText(card.description)

        self.units_table.setRowCount(0)
        for u in card.units:
            self.add_unit_row(u.label, u.area_text, u.price_text, u.status)

        self._media_items = [sc.MediaItem.from_dict(m_item.to_dict()) for m_item in card.media]
        self._refresh_media_list(select_row=0 if self._media_items else -1)

    # ------------------------------------------------------------------ Units editing
    def add_unit_row(
        self,
        label: str = "",
        area_text: str = "",
        price_text: str = "",
        status: str = "Available",
    ) -> int:
        """Append one row to the unit table and return its row index."""
        r = self.units_table.rowCount()
        self.units_table.insertRow(r)
        for col, text in enumerate((label, area_text, price_text, status or "Available")):
            self.units_table.setItem(r, col, QtWidgets.QTableWidgetItem(str(text)))
        return r

    def _remove_selected_unit(self) -> None:
        rows = sorted({idx.row() for idx in self.units_table.selectedIndexes()}, reverse=True)
        for r in rows:
            self.units_table.removeRow(r)

    def _insert_sample_units(self) -> None:
        cur = self.currency_combo.currentText() or "RM"
        samples = [
            ("Studio", "480 ft²", f"{cur} 285,000", "Available"),
            ("1 BR", "650 ft²", f"{cur} 380,000", "Available"),
            ("2 BR", "920 ft²", f"{cur} 540,000", "Reserved"),
            ("Penthouse", "1,850 ft²", f"{cur} 1,180,000", "Available"),
        ]
        for row in samples:
            self.add_unit_row(*row)

    # ------------------------------------------------------------------ Media editing
    def add_media_from_file(self, path: str | Path, kind: str = "photo", title: str = "") -> sc.MediaItem:
        """Load an offline image file via Pillow and append it to the card's gallery."""
        item = sc.media_item_from_file(path, title=title, kind=kind)
        self._media_items.append(item)
        self._refresh_media_list(select_row=len(self._media_items) - 1)
        return item

    def _browse_and_add_media(self, kind: str) -> None:
        caption = "Select Floor Plan Image" if kind == "floorplan" else "Select Property Photo"
        files, _ = QtWidgets.QFileDialog.getOpenFileNames(self, caption, "", _IMAGE_FILTER)
        for fpath in files:
            try:
                self.add_media_from_file(fpath, kind=kind)
            except Exception as exc:
                QtWidgets.QMessageBox.warning(self, "Could Not Load Image", f"{Path(fpath).name}: {exc}")

    def _remove_selected_media(self) -> None:
        row = self.media_list.currentRow()
        if 0 <= row < len(self._media_items):
            del self._media_items[row]
            nxt = min(row, len(self._media_items) - 1)
            self._refresh_media_list(select_row=nxt)

    def _refresh_media_list(self, select_row: int = -1) -> None:
        self.media_list.blockSignals(True)
        self.media_list.clear()
        for m in self._media_items:
            tag = "[Floor Plan]" if m.kind == "floorplan" else "[Photo]"
            self.media_list.addItem(f"{tag}  {m.title or 'Untitled'}")
        self.media_list.blockSignals(False)

        n = len(self._media_items)
        self.media_count_chip.setText(f"{n} item" if n == 1 else f"{n} items")
        if 0 <= select_row < n:
            self.media_list.setCurrentRow(select_row)
            self._on_media_selected(select_row)
        else:
            self._on_media_selected(-1)

    def _on_media_selected(self, row: int) -> None:
        if 0 <= row < len(self._media_items):
            item = self._media_items[row]
            self.media_title_edit.setEnabled(True)
            self.media_title_edit.blockSignals(True)
            self.media_title_edit.setText(item.title)
            self.media_title_edit.blockSignals(False)
            pix = _media_qpixmap(item)
            if not pix.isNull():
                w = max(240, self.preview_label.width() - 8)
                h = max(160, self.preview_label.height() - 8)
                pal = _palette_colors()
                bg = "#f4f7fb" if item.kind == "floorplan" else pal["panel"]
                self.preview_label.setPixmap(_rounded_fit_pixmap(pix, w, h, radius=8.0, bg_color=bg))
                self.preview_label.setText("")
            else:
                self.preview_label.setPixmap(QtGui.QPixmap())
                self.preview_label.setText("Preview unavailable")
        else:
            self.media_title_edit.setEnabled(False)
            self.media_title_edit.clear()
            self.preview_label.setPixmap(QtGui.QPixmap())
            self.preview_label.setText("No photo or floor plan selected")

    def _on_media_title_edited(self, text: str) -> None:
        row = self.media_list.currentRow()
        if 0 <= row < len(self._media_items):
            self._media_items[row].title = text
            tag = "[Floor Plan]" if self._media_items[row].kind == "floorplan" else "[Photo]"
            it = self.media_list.item(row)
            if it is not None:
                it.setText(f"{tag}  {text or 'Untitled'}")

    # ------------------------------------------------------------------ Save / Clear
    def build_card(self) -> sc.BuildingCard:
        """Assemble a :class:`BuildingCard` from current dialog fields."""
        bid = int(self._current_bid if self._current_bid is not None else 0)
        units: list[sc.UnitSpec] = []
        for r in range(self.units_table.rowCount()):
            vals = [
                (self.units_table.item(r, c).text().strip() if self.units_table.item(r, c) else "")
                for c in range(4)
            ]
            if any(vals[:3]):
                units.append(
                    sc.UnitSpec(
                        label=vals[0] or f"Unit {r + 1}",
                        area_text=vals[1],
                        price_text=vals[2],
                        status=vals[3] or "Available",
                    )
                )
        return sc.BuildingCard(
            bid=bid,
            title=self.title_edit.text().strip() or f"Building #{bid}",
            subtitle=self.subtitle_edit.text().strip(),
            year=self.year_edit.text().strip(),
            status=self.status_combo.currentText() or "Available",
            currency=self.currency_combo.currentText() or "RM",
            description=self.description_edit.toPlainText().strip(),
            units=units,
            media=[sc.MediaItem.from_dict(m.to_dict()) for m in self._media_items],
        )

    def _mark_project_dirty(self) -> None:
        if hasattr(self.project, "dirty"):
            try:
                self.project.dirty = True
            except Exception:
                pass

    def _on_save(self) -> None:
        if self._current_bid is None:
            self.reject()
            return
        card = self.build_card()
        sc.set_card(self.project, self._current_bid, card)
        self._mark_project_dirty()
        self.accept()

    def _on_clear_card(self) -> None:
        if self._current_bid is None:
            return
        if sc.delete_card(self.project, self._current_bid):
            self._mark_project_dirty()
        self._populate_buildings(initial_bid=self._current_bid)


# ------------------------------------------------------------------ Menu / Context helpers
def add_menu_entry(menu: QtWidgets.QMenu, win: Any) -> QtGui.QAction:
    """Add ``Showcase & Property Cards…`` to *menu*, wired to ``win.open_showcase_editor()``."""
    act = menu.addAction("Showcase && Property Cards…")
    act.triggered.connect(lambda *_: win.open_showcase_editor())
    return act


def add_context_action(menu: QtWidgets.QMenu, win: Any, bid: int) -> QtGui.QAction:
    """Add ``Property showcase card…`` to a building right-click menu."""
    act = menu.addAction("Property showcase card…")
    act.triggered.connect(lambda *_, b=int(bid): win.open_showcase_editor(b))
    return act


# ==============================================================================
# ShowcaseTools — MainWindow Mixin (zero method clashes; internal prefix _sc_)
# ==============================================================================
class ShowcaseTools:
    """MainWindow mixin powering clickable 3D Property Cards, fly-to camera, and day–night playback."""

    def _sc_init(self) -> None:
        """Create the floating ShowcaseCardOverlay, timers, and signal wiring."""
        ov = getattr(self, "present_overlay", None)
        self.showcase_card = ShowcaseCardOverlay(ov)
        self.showcase_card.hide()
        theme_name = getattr(self, "theme_name", "light")
        self.showcase_card.retint(theme_name)

        if ov is not None and hasattr(ov, "register_floating_widget"):
            ov.register_floating_widget(self.showcase_card, "top_right")

        self.showcase_card.closeRequested.connect(self._sc_hide_card)
        self.showcase_card.editRequested.connect(self.open_showcase_editor)
        self.showcase_card.prevBuildingRequested.connect(lambda: self._sc_tour_step(-1))
        self.showcase_card.nextBuildingRequested.connect(lambda: self._sc_tour_step(1))

        self._sc_fly_timer = QtCore.QTimer(self)
        self._sc_fly_timer.setInterval(20)
        self._sc_fly_timer.timeout.connect(self._sc_fly_tick)

        self._sc_sun_timer = QtCore.QTimer(self)
        self._sc_sun_timer.setInterval(140)
        self._sc_sun_timer.timeout.connect(self._sc_sun_tick)

        self._sc_active_bid: int | None = None
        self._sc_fly_state: dict[str, Any] | None = None
        self._sc_dynamic_sky: bool = False

    def _sc_present_click(self, x: int, y: int) -> None:
        """Handle a read-only click on the 3D view while in Present mode."""
        hit = None
        try:
            hit = self._model_hit(x, y)
        except Exception:
            hit = None

        if isinstance(hit, dict):
            bid = hit.get("bid")
            if bid is not None and self.project.building(bid) is not None:
                self._sc_focus_building(int(bid), fly=True)
                return

        card = getattr(self, "showcase_card", None)
        if card is not None and not card.isHidden():
            self._sc_hide_card()

    def _sc_focus_building(self, bid: int, fly: bool = True) -> None:
        """Open the showcase card for *bid* and optionally fly the 3D camera smoothly to frame it."""
        bid_int = int(bid)
        card = sc.effective_card(self.project, bid_int)
        metrics = sc.building_metrics(self.project, bid_int)

        if hasattr(self, "showcase_card") and self.showcase_card is not None:
            self.showcase_card.set_card(card, metrics)
            self.showcase_card.show()
            self.showcase_card.raise_()

        ov = getattr(self, "present_overlay", None)
        if ov is not None and hasattr(ov, "relayout"):
            ov.relayout()

        self._sc_active_bid = bid_int

        if fly:
            b = self.project.building(bid_int)
            if b is not None:
                turn_timer = getattr(self, "_turn_timer", None)
                if turn_timer is not None and turn_timer.isActive():
                    turn_timer.stop()
                    if ov is not None and hasattr(ov, "set_turning"):
                        ov.set_turning(False)
                try:
                    cam = self.main_view.renderer.GetActiveCamera()
                    cur_pos = tuple(float(v) for v in cam.GetPosition())
                    cur_focal = tuple(float(v) for v in cam.GetFocalPoint())
                except Exception:
                    cur_pos, cur_focal = None, None

                end_pos, end_focal = sc.camera_pose_for_building(
                    b, current_pos=cur_pos, current_focal=cur_focal
                )
                if cur_pos is not None and cur_focal is not None:
                    self._sc_fly_state = {
                        "start_pos": cur_pos,
                        "start_focal": cur_focal,
                        "end_pos": end_pos,
                        "end_focal": end_focal,
                        "t0": time.monotonic(),
                        "duration": 0.55,
                    }
                    self._sc_fly_timer.start()

    def _sc_fly_tick(self) -> None:
        """Advance smooth cubic ease-out camera fly-to animation."""
        st = getattr(self, "_sc_fly_state", None)
        if st is None or not getattr(self, "is_presenting", True):
            self._sc_fly_timer.stop()
            self._sc_fly_state = None
            return

        elapsed = time.monotonic() - st["t0"]
        t = elapsed / max(0.05, float(st["duration"]))
        pos, focal = sc.interpolate_camera_pose(
            st["start_pos"], st["start_focal"], st["end_pos"], st["end_focal"], t
        )
        try:
            ren = self.main_view.renderer
            cam = ren.GetActiveCamera()
            cam.SetPosition(*pos)
            cam.SetFocalPoint(*focal)
            ren.ResetCameraClippingRange()
            self.plotter.render()
        except Exception:
            self._sc_fly_timer.stop()
            self._sc_fly_state = None
            return

        if t >= 1.0:
            self._sc_fly_timer.stop()
            self._sc_fly_state = None

    def _sc_hide_card(self) -> None:
        """Hide the floating showcase card and relayout PresentOverlay's click mask."""
        card = getattr(self, "showcase_card", None)
        if card is not None:
            card.hide()
        self._sc_active_bid = None
        ov = getattr(self, "present_overlay", None)
        if ov is not None and hasattr(ov, "relayout"):
            ov.relayout()

    def _sc_tour_step(self, delta: int = 1) -> None:
        """Step to the next/previous visible building (custom-card buildings first) and fly to it."""
        hidden = set(getattr(self, "hidden_ids", ()) or ())
        visible_ids = [b.id for b in getattr(self.project, "buildings", ()) if b.id not in hidden]
        if not visible_ids:
            return

        with_card = [bid for bid in visible_ids if sc.get_card(self.project, bid) is not None]
        without_card = [bid for bid in visible_ids if bid not in with_card]
        ordered = with_card + without_card

        active = getattr(self, "_sc_active_bid", None)
        if active in ordered:
            idx = (ordered.index(active) + int(delta)) % len(ordered)
        else:
            idx = 0 if int(delta) >= 0 else len(ordered) - 1

        self._sc_focus_building(ordered[idx], fly=True)

    def _sc_set_sun_playing(self, on: bool) -> None:
        """Start or pause smooth day–night timeline playback."""
        playing = bool(on)
        timer = getattr(self, "_sc_sun_timer", None)
        if timer is not None:
            if playing:
                timer.start()
            else:
                timer.stop()
        ov = getattr(self, "present_overlay", None)
        if ov is not None and hasattr(ov, "set_sun_playing"):
            ov.set_sun_playing(playing)

    def _sc_sun_tick(self) -> None:
        """Advance sun_time by +1 quarter-hour smoothly (wrapping lo..hi)."""
        if not getattr(self, "is_presenting", False):
            self._sc_set_sun_playing(False)
            return
        sun_slider = getattr(self, "sun_time", None)
        if sun_slider is None:
            self._sc_set_sun_playing(False)
            return
        lo = int(sun_slider.minimum())
        hi = int(sun_slider.maximum())
        cur = int(sun_slider.value())
        nxt = lo if cur >= hi else cur + 1

        ov = getattr(self, "present_overlay", None)
        if ov is not None and hasattr(ov, "set_sun"):
            ov.set_sun(nxt)
        if hasattr(self, "_present_sun"):
            self._present_sun(nxt)

    def _sc_apply_dynamic_sky(self, quarter_val: int) -> None:
        """Apply the deterministic 24-hour gradient sky and golden/day/moon light tint."""
        from .. import sky_lighting as sl

        hour = float(quarter_val) / 4.0
        el: float | None = None
        try:
            from ..modeling import sun_direction

            lat, doy, _h = self._sun_params()
            _vec, el, _az = sun_direction(lat, doy, hour)
        except Exception:
            el = None

        state = sl.sky_and_sun_for_time(hour, elevation_deg=el)
        self._sc_dynamic_sky = True

        ren = getattr(getattr(self, "main_view", None), "renderer", None)
        if ren is not None:
            sl.apply_sky_to_renderer(ren, state)

        cmp_split = getattr(self, "compare", None)
        if cmp_split is not None and hasattr(cmp_split, "set_background"):
            try:
                if getattr(cmp_split, "active", False):
                    cmp_split.set_background(state.sky_bottom, state.sky_top)
            except Exception:
                pass

        # Tint active scene / fill lights smoothly for dawn, golden hour, midday, and moonlight
        try:
            lights = ren.GetLights() if ren is not None and hasattr(ren, "GetLights") else None
            if lights is not None:
                lights.InitTraversal()
                while True:
                    light = lights.GetNextItem()
                    if light is None:
                        break
                    is_head = bool(light.LightTypeIsHeadlight()) if hasattr(light, "LightTypeIsHeadlight") else False
                    if is_head:
                        light.SetColor(*state.fill_color)
                        light.SetIntensity(float(state.fill_intensity))
                    else:
                        light.SetColor(*state.sun_color)
                        light.SetIntensity(float(state.sun_intensity))
        except Exception:
            pass

        plotter = getattr(self, "plotter", None)
        if plotter is not None and hasattr(plotter, "render"):
            try:
                plotter.render()
            except Exception:
                pass

    def _sc_stop_all(self) -> None:
        """Stop fly-to & day–night playback timers, hide the card, and reset dynamic sky state."""
        for attr in ("_sc_fly_timer", "_sc_sun_timer"):
            timer = getattr(self, attr, None)
            if timer is not None:
                timer.stop()
        self._sc_fly_state = None
        ov = getattr(self, "present_overlay", None)
        if ov is not None and hasattr(ov, "set_sun_playing"):
            ov.set_sun_playing(False)
        self._sc_hide_card()
        self._sc_dynamic_sky = False

    def open_showcase_editor(self, bid: int | None = None) -> ShowcaseEditorDialog:
        """Open the Showcase & Property Cards editor dialog and refresh active card on save."""
        dlg = ShowcaseEditorDialog(self.project, bid=bid, parent=self)
        dlg.finished.connect(dlg.deleteLater)  # else each one opened stays a hidden child of the window
        accepted = dlg.exec() == QtWidgets.QDialog.Accepted
        if (
            accepted
            and getattr(self, "is_presenting", False)
            and getattr(self, "_sc_active_bid", None) is not None
            and getattr(self, "showcase_card", None) is not None
        ):
            active = int(self._sc_active_bid)
            self.showcase_card.set_card(
                sc.effective_card(self.project, active),
                sc.building_metrics(self.project, active),
            )
            ov = getattr(self, "present_overlay", None)
            if ov is not None and hasattr(ov, "relayout"):
                ov.relayout()
        return dlg
