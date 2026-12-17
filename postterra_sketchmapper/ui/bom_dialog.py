"""Structural Framing & Bill of Materials (BOM) / Cost Estimator dialog.

Two tabs:
  1. "A-Frame & Steel Calculator" — parametric dimensions (m with live ft
     readouts), editable Malaysian RM (or custom currency) unit rates,
     live 2D framing grid & elevation diagram, and itemized BOM table.
  2. "Current Project Takeoff" — live BOM calculated from the open SketchMapper
     Project (buildings + placed A-frame / steel framing components).
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from ..framing_bom import (
    AFrameBomSpec,
    BomReport,
    calculate_aframe_bom,
    calculate_project_bom,
    m_to_ft,
)
from . import theme


def _available_aframe_keys() -> set[str]:
    """Return whichever of {'aframe_frame', 'aframe_cabin'} are registered in designs.BY_KEY."""
    try:
        from .. import designs
        by_key = getattr(designs, "BY_KEY", {}) or {}
        return {k for k in ("aframe_frame", "aframe_cabin") if k in by_key}
    except Exception:
        return set()


def add_menu_entry(menu: QtWidgets.QMenu, win) -> QtGui.QAction:
    """Add 'Framing & BOM Calculator…' to *menu* (for gui.py File/Tools menu)."""
    act = menu.addAction("Framing && BOM Calculator…")
    act.triggered.connect(lambda *_: open_bom_dialog(win))
    return act


def open_bom_dialog(win) -> "FramingBomDialog":
    """Open (or raise & refresh) the window's Framing & BOM Calculator dialog."""
    dlg = getattr(win, "_bom_dialog", None)
    prj = getattr(win, "project", None)

    def _place_on_win(key: str, params: dict) -> bool:
        p = getattr(win, "project", None)
        if p is None:
            return False
        from .. import designs
        if key not in designs.BY_KEY:
            return False
        designs.place_model(p, key, (0.0, 0.0, 0.0), values=params)
        for hook in ("_after_model_change", "refresh_scene", "refresh", "_rebuild_scene"):
            fn = getattr(win, hook, None)
            if callable(fn):
                try:
                    fn()
                except Exception:
                    pass
                break
        return True

    if dlg is None:
        dlg = FramingBomDialog(project=prj, place_callback=_place_on_win, parent=win)
        win._bom_dialog = dlg
    else:
        dlg.set_project(prj)
        dlg.refresh_project_takeoff()
    dlg.show()
    dlg.raise_()
    dlg.activateWindow()
    return dlg


class FramingGridWidget(QtWidgets.QWidget):
    """2D structural framing plan + A-frame cross-section schematic painter.

    Draws:
      - Primary 2"x4" C-Purlin beams (crimson/red lines with numbered column labels 1..N)
      - Secondary 1.5"x3" Hollow Steel joists (slate lines with numbered row labels 1..M)
      - Concrete piers under primary beams (filled rectangles)
      - Cabin vs Front Deck zone shading and clean metric/imperial dimensions
      - Right-side A-frame cross-section showing peak height and slope length
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._report: BomReport | None = None
        self.setMinimumSize(420, 230)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Expanding,
        )

    def set_report(self, report: BomReport | None) -> None:
        self._report = report
        self.update()

    def _colors(self) -> dict[str, QtGui.QColor]:
        pal = theme.palette()
        bg = QtGui.QColor(pal.get("field", "#ffffff"))
        dark = bg.lightness() < 128
        if dark:
            return {
                "bg": QtGui.QColor("#181c23"),
                "border": QtGui.QColor("#2f3644"),
                "cabin_fill": QtGui.QColor(55, 138, 221, 24),
                "deck_fill": QtGui.QColor(214, 158, 72, 34),
                "beam": QtGui.QColor("#e05a5a"),
                "joist": QtGui.QColor("#9aa7b8"),
                "pier_fill": QtGui.QColor("#7d8794"),
                "pier_edge": QtGui.QColor("#d0d6df"),
                "text": QtGui.QColor("#e4e6ea"),
                "muted": QtGui.QColor("#9aa3b0"),
                "accent": QtGui.QColor("#5aa2ee"),
                "badge_bg": QtGui.QColor("#232934"),
            }
        return {
            "bg": QtGui.QColor("#fbfbf8"),
            "border": QtGui.QColor("#d3d1c7"),
            "cabin_fill": QtGui.QColor(24, 95, 165, 16),
            "deck_fill": QtGui.QColor(186, 126, 52, 28),
            "beam": QtGui.QColor("#b83232"),
            "joist": QtGui.QColor("#334155"),
            "pier_fill": QtGui.QColor("#64748b"),
            "pier_edge": QtGui.QColor("#1e293b"),
            "text": QtGui.QColor("#1f2933"),
            "muted": QtGui.QColor("#5f6b7a"),
            "accent": QtGui.QColor("#185fa5"),
            "badge_bg": QtGui.QColor("#f1efe8"),
        }

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        del event
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        c = self._colors()

        rect = self.rect().adjusted(1, 1, -1, -1)
        p.setPen(QtGui.QPen(c["border"], 1.0))
        p.setBrush(c["bg"])
        p.drawRoundedRect(rect, 8, 8)

        rep = self._report
        if rep is None or not rep.grid.get("primary_beams"):
            p.setPen(c["muted"])
            p.drawText(rect, Qt.AlignmentFlag.AlignCenter, "No framing grid to display")
            p.end()
            return

        grid = rep.grid
        w_m = float(grid.get("width_m", 0.0))
        tot_l_m = float(grid.get("total_length_m", 0.0))
        deck_m = float(grid.get("deck_depth_m", 0.0))
        cabin_l_m = float(grid.get("cabin_length_m", tot_l_m - deck_m))
        if w_m <= 0.0 or tot_l_m <= 0.0:
            p.end()
            return

        # Split canvas: left ~68% for 2D plan grid, right ~32% for A-frame cross-section + legend
        has_elevation = float(rep.summary.get("peak_height_m", 0.0)) > 0.0
        plan_right = int(rect.width() * (0.68 if has_elevation else 0.96))

        # Title bar inside canvas
        title_font = QtGui.QFont(self.font())
        title_font.setPointSize(max(8, title_font.pointSize() - 1))
        title_font.setBold(True)
        p.setFont(title_font)
        p.setPen(c["text"])
        p.drawText(
            QtCore.QRect(rect.left() + 12, rect.top() + 6, plan_right - 16, 18),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            f"2D Framing Grid Plan  ({len(grid['primary_beams'])} beams × {len(grid['secondary_joists'])} joists · {len(grid['pier_xy'])} piers)",
        )

        # Plan drawing area
        pad_l, pad_t, pad_r, pad_b = 34, 44, 24, 34
        avail_w = max(40.0, plan_right - pad_l - pad_r)
        avail_h = max(40.0, rect.height() - pad_t - pad_b)
        scale = min(avail_w / w_m, avail_h / tot_l_m)
        draw_w = w_m * scale
        draw_h = tot_l_m * scale
        ox = rect.left() + pad_l + (avail_w - draw_w) * 0.5
        oy = rect.top() + pad_t + (avail_h - draw_h) * 0.5

        def to_px(x_m: float, y_m: float) -> QtCore.QPointF:
            # y=0 (front edge of deck) at bottom; y=tot_l_m (rear of cabin) at top
            return QtCore.QPointF(ox + x_m * scale, oy + (tot_l_m - y_m) * scale)

        # Cabin & Deck shaded rectangles
        cabin_top = to_px(0.0, tot_l_m)
        cabin_bot = to_px(w_m, deck_m)
        cabin_rect = QtCore.QRectF(cabin_top, cabin_bot)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(c["cabin_fill"])
        p.drawRect(cabin_rect)

        if deck_m > 1e-6:
            deck_top = to_px(0.0, deck_m)
            deck_bot = to_px(w_m, 0.0)
            deck_rect = QtCore.QRectF(deck_top, deck_bot)
            p.setBrush(c["deck_fill"])
            p.drawRect(deck_rect)

        # Draw concrete piers first (under beams)
        pier_w = max(5.0, min(10.0, scale * 0.24))
        pier_h = max(5.0, min(10.0, scale * 0.24))
        p.setPen(QtGui.QPen(c["pier_edge"], 1.0))
        p.setBrush(c["pier_fill"])
        for px_m, py_m in grid.get("pier_xy", []):
            pt = to_px(px_m, py_m)
            p.drawRect(QtCore.QRectF(pt.x() - pier_w * 0.5, pt.y() - pier_h * 0.5, pier_w, pier_h))

        # Draw 1.5"x3" secondary joists (horizontal) + numbered row labels on left
        label_font = QtGui.QFont(self.font())
        label_font.setPointSize(max(7, label_font.pointSize() - 2))
        p.setFont(label_font)
        joists = grid.get("secondary_joists", [])
        joist_step_label = 1 if len(joists) <= 16 else (2 if len(joists) <= 30 else 4)
        for idx, j in enumerate(joists):
            p1 = to_px(*j["p1"])
            p2 = to_px(*j["p2"])
            pen = QtGui.QPen(c["joist"], 1.2)
            if j.get("in_deck"):
                pen.setStyle(Qt.PenStyle.DashLine)
            p.setPen(pen)
            p.drawLine(p1, p2)
            if idx % joist_step_label == 0 or idx == len(joists) - 1:
                p.setPen(c["muted"])
                p.drawText(
                    QtCore.QRectF(ox - 26, p1.y() - 7, 22, 14),
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                    str(j["label"]),
                )

        # Draw 2"x4" C-Purlin primary beams (vertical crimson lines) + numbered column badges on top
        beams = grid.get("primary_beams", [])
        beam_step_label = 1 if len(beams) <= 12 else 2
        for idx, b in enumerate(beams):
            p1 = to_px(*b["p1"])
            p2 = to_px(*b["p2"])
            p.setPen(QtGui.QPen(c["beam"], 2.0))
            p.drawLine(p1, p2)
            if idx % beam_step_label == 0 or idx == len(beams) - 1:
                p.setPen(c["beam"])
                p.drawText(
                    QtCore.QRectF(p2.x() - 10, oy - 18, 20, 14),
                    Qt.AlignmentFlag.AlignCenter,
                    str(b["label"]),
                )

        # Cabin / Deck threshold separator label
        if deck_m > 1e-6:
            y_thr = to_px(0.0, deck_m).y()
            p.setPen(QtGui.QPen(c["accent"], 1.5, Qt.PenStyle.DashDotLine))
            p.drawLine(QtCore.QPointF(ox, y_thr), QtCore.QPointF(ox + draw_w, y_thr))
            p.setPen(c["accent"])
            p.drawText(
                QtCore.QRectF(ox + 4, y_thr + 2, draw_w - 8, 14),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop,
                f"Deck ({deck_m:.2f} m / {m_to_ft(deck_m):.1f} ft)",
            )

        # Bottom width dimension text (use full plan panel width so text never clips)
        p.setPen(c["text"])
        p.drawText(
            QtCore.QRectF(rect.left() + 8, oy + draw_h + 6, plan_right - 16, 16),
            Qt.AlignmentFlag.AlignCenter,
            f"Width: {w_m:.2f} m ({m_to_ft(w_m):.1f} ft) · Cabin {cabin_l_m:.2f} m"
            + (f" + Deck {deck_m:.2f} m" if deck_m > 1e-6 else "")
            + f" · Grid {float(grid.get('spacing_m', 0.61)):.2f} m",
        )

        # Right side: A-frame elevation schematic + legend
        if has_elevation:
            sep_x = rect.left() + plan_right
            p.setPen(QtGui.QPen(c["border"], 1.0, Qt.PenStyle.DotLine))
            p.drawLine(sep_x, rect.top() + 10, sep_x, rect.bottom() - 10)

            elev_left = sep_x + 12
            elev_w = max(80, rect.right() - elev_left - 12)
            p.setFont(title_font)
            p.setPen(c["text"])
            p.drawText(
                QtCore.QRect(elev_left, rect.top() + 6, elev_w, 18),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                "A-Frame Elevation",
            )

            peak_h = float(rep.summary.get("peak_height_m", 7.4))
            slope_m = float(rep.summary.get("slope_length_m", 0.0))
            ex_area_h = max(60.0, rect.height() - 110)
            es = min((elev_w - 20) / max(w_m, 1.0), (ex_area_h - 14) / max(peak_h, 1.0))
            ew = w_m * es
            eh = peak_h * es
            ecx = elev_left + elev_w * 0.5
            ebot = rect.top() + 34 + eh

            left_pt = QtCore.QPointF(ecx - ew * 0.5, ebot)
            right_pt = QtCore.QPointF(ecx + ew * 0.5, ebot)
            peak_pt = QtCore.QPointF(ecx, ebot - eh)
            collar_y = ebot - eh * 0.45
            collar_half = ew * 0.5 * (1.0 - 0.45)

            # Sloped roof rafters
            tri = QtGui.QPolygonF([left_pt, peak_pt, right_pt])
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(c["cabin_fill"])
            p.drawPolygon(tri)

            p.setPen(QtGui.QPen(c["beam"], 2.2))
            p.drawLine(left_pt, peak_pt)
            p.drawLine(right_pt, peak_pt)
            p.drawLine(left_pt, right_pt)

            # Collar tie
            p.setPen(QtGui.QPen(c["joist"], 1.5))
            p.drawLine(QtCore.QPointF(ecx - collar_half, collar_y), QtCore.QPointF(ecx + collar_half, collar_y))

            # Peak height centreline
            p.setPen(QtGui.QPen(c["accent"], 1.0, Qt.PenStyle.DashLine))
            p.drawLine(QtCore.QPointF(ecx, ebot), peak_pt)

            p.setFont(label_font)
            p.setPen(c["text"])
            p.drawText(
                QtCore.QRectF(elev_left, ebot + 4, elev_w, 15),
                Qt.AlignmentFlag.AlignCenter,
                f"H={peak_h:.2f}m · Slope={slope_m:.2f}m",
            )

            # Compact legend below elevation
            leg_y = int(ebot + 24)
            items = [
                (c["beam"], '2"x4" C-Purlin (Beams/Rafters)'),
                (c["joist"], '1.5"x3" Hollow (Joists/Purlins)'),
                (c["pier_fill"], "Concrete Pier Block"),
            ]
            for color, text in items:
                if leg_y + 14 > rect.bottom() - 4:
                    break
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(color)
                p.drawRoundedRect(elev_left, leg_y + 3, 12, 6, 2, 2)
                p.setPen(c["muted"])
                p.drawText(
                    QtCore.QRect(elev_left + 17, leg_y, elev_w - 17, 14),
                    Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                    text,
                )
                leg_y += 16

        p.end()


def _populate_bom_table(table: QtWidgets.QTableWidget, report: BomReport) -> None:
    cur = report.currency.strip() or "RM"
    table.setColumnCount(7)
    table.setHorizontalHeaderLabels([
        "Category",
        "Item",
        "Qty",
        "Unit",
        f"Rate ({cur})",
        f"Subtotal ({cur})",
        "Specification & Notes",
    ])
    table.setRowCount(len(report.lines))
    for row, line in enumerate(report.lines):
        qty_s = f"{int(round(line.qty)):,}" if abs(line.qty - round(line.qty)) < 1e-6 else f"{line.qty:,.1f}"
        detail = " · ".join(p for p in (line.spec, line.notes) if p)
        cells = [
            (line.category, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
            (line.item, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
            (qty_s, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
            (line.unit, Qt.AlignmentFlag.AlignCenter),
            (f"{line.unit_rate:,.2f}", Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
            (f"{line.subtotal:,.2f}", Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
            (detail, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
        ]
        for col, (text, align) in enumerate(cells):
            item = QtWidgets.QTableWidgetItem(text)
            item.setTextAlignment(align)
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            if col == 5:
                font = item.font()
                font.setBold(True)
                item.setFont(font)
            table.setItem(row, col, item)
    hdr = table.horizontalHeader()
    for col in range(6):
        hdr.setSectionResizeMode(col, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
    hdr.setSectionResizeMode(6, QtWidgets.QHeaderView.ResizeMode.Stretch)


class FramingBomDialog(QtWidgets.QDialog):
    """Interactive Structural Framing & Bill of Materials (BOM) / Cost Estimator."""

    def __init__(
        self,
        project=None,
        place_callback: Callable[[str, dict], object] | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self.project = project
        self._place_callback = place_callback
        self._aframe_report: BomReport | None = None
        self._project_report: BomReport | None = None

        self.setWindowTitle("Structural Framing & BOM Cost Calculator")
        self.resize(1180, 760)
        self.setMinimumSize(920, 600)

        self._build_ui()
        self._recalculate_aframe()
        self.refresh_project_takeoff()
        self._update_place_buttons()
        self._update_grand_total_banner()

    def set_project(self, project) -> None:
        self.project = project
        self._update_place_buttons()

    # ------------------------------------------------------------------ UI construction
    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        # Header
        head_row = QtWidgets.QHBoxLayout()
        title_lbl = QtWidgets.QLabel("Structural Framing & Bill of Materials (BOM)")
        title_font = QtGui.QFont(title_lbl.font())
        title_font.setPointSize(title_font.pointSize() + 3)
        title_font.setBold(True)
        title_lbl.setFont(title_font)
        sub_lbl = QtWidgets.QLabel(
            '2"x4" C-Purlin · 1.5"x3" Hollow Steel · Concrete Piers · Wall/Roof Lining · Atap · Lantai'
        )
        sub_lbl.setProperty("muted", True)
        head_col = QtWidgets.QVBoxLayout()
        head_col.setSpacing(2)
        head_col.addWidget(title_lbl)
        head_col.addWidget(sub_lbl)
        head_row.addLayout(head_col, 1)
        root.addLayout(head_row)

        # Tabs
        self.tabs = QtWidgets.QTabWidget()
        root.addWidget(self.tabs, 1)

        self._build_aframe_tab()
        self._build_project_tab()
        self.tabs.currentChanged.connect(lambda *_: self._update_grand_total_banner())

        # Grand total banner + action bar
        footer_frame = QtWidgets.QFrame()
        footer_frame.setFrameShape(QtWidgets.QFrame.Shape.StyledPanel)
        footer_lay = QtWidgets.QHBoxLayout(footer_frame)
        footer_lay.setContentsMargins(12, 8, 12, 8)
        footer_lay.setSpacing(10)

        total_col = QtWidgets.QVBoxLayout()
        total_col.setSpacing(1)
        self.grand_total_label = QtWidgets.QLabel("Grand Total: RM 0.00")
        gt_font = QtGui.QFont(self.grand_total_label.font())
        gt_font.setPointSize(gt_font.pointSize() + 4)
        gt_font.setBold(True)
        self.grand_total_label.setFont(gt_font)

        self.breakdown_label = QtWidgets.QLabel("")
        self.status_label = QtWidgets.QLabel("")
        total_col.addWidget(self.grand_total_label)
        total_col.addWidget(self.breakdown_label)
        footer_lay.addLayout(total_col, 1)
        footer_lay.addWidget(self.status_label)

        self.btn_place_frame = QtWidgets.QPushButton("Place Frame (Phase 1)")
        self.btn_place_frame.setToolTip("Place a Phase 1 A-Frame Timber/Steel Frame into the 3D scene")
        self.btn_place_frame.clicked.connect(lambda: self._place_design("aframe_frame"))

        self.btn_place_cabin = QtWidgets.QPushButton("Place Finished Cabin (Phase 2)")
        self.btn_place_cabin.setToolTip("Place a Phase 2 Finished A-Frame Cabin into the 3D scene")
        self.btn_place_cabin.clicked.connect(lambda: self._place_design("aframe_cabin"))

        self.btn_copy_quote = QtWidgets.QPushButton("Copy Quote")
        self.btn_copy_quote.clicked.connect(self.copy_quote)

        self.btn_export_txt = QtWidgets.QPushButton("Export Quote…")
        self.btn_export_txt.clicked.connect(lambda: self.export_text())

        self.btn_export_csv = QtWidgets.QPushButton("Export CSV…")
        self.btn_export_csv.setDefault(True)
        self.btn_export_csv.clicked.connect(lambda: self.export_csv())

        for btn in (
            self.btn_place_frame,
            self.btn_place_cabin,
            self.btn_copy_quote,
            self.btn_export_txt,
            self.btn_export_csv,
        ):
            footer_lay.addWidget(btn)

        root.addWidget(footer_frame)

    def _make_dspin(
        self,
        val: float,
        lo: float,
        hi: float,
        step: float,
        decimals: int = 2,
        suffix: str = "",
    ) -> QtWidgets.QDoubleSpinBox:
        sb = QtWidgets.QDoubleSpinBox()
        sb.setRange(lo, hi)
        sb.setSingleStep(step)
        sb.setDecimals(decimals)
        sb.setValue(val)
        if suffix:
            sb.setSuffix(suffix)
        sb.valueChanged.connect(self._on_inputs_changed)
        return sb

    def _build_aframe_tab(self) -> None:
        tab = QtWidgets.QWidget()
        split = QtWidgets.QHBoxLayout(tab)
        split.setContentsMargins(8, 8, 8, 8)
        split.setSpacing(12)

        # Left input panel (inside scroll area so it never clips on smaller displays)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFixedWidth(340)

        left_box = QtWidgets.QWidget()
        left_lay = QtWidgets.QVBoxLayout(left_box)
        left_lay.setContentsMargins(0, 0, 8, 0)
        left_lay.setSpacing(8)

        defaults = AFrameBomSpec()

        # Group 1: Geometry & Framing Grid
        g_dim = QtWidgets.QGroupBox("Dimensions && Grid")
        f_dim = QtWidgets.QFormLayout(g_dim)
        f_dim.setContentsMargins(10, 10, 10, 10)
        f_dim.setHorizontalSpacing(8)
        f_dim.setVerticalSpacing(5)

        self.spin_width = self._make_dspin(defaults.width_m, 1.5, 30.0, 0.1, 2, " m")
        self.spin_length = self._make_dspin(defaults.length_m, 1.5, 40.0, 0.1, 2, " m")
        self.spin_peak = self._make_dspin(defaults.peak_height_m, 2.0, 20.0, 0.1, 2, " m")
        self.spin_deck = self._make_dspin(defaults.deck_depth_m, 0.0, 15.0, 0.1, 2, " m")
        self.spin_spacing = self._make_dspin(defaults.joist_spacing_m, 0.3, 2.0, 0.05, 2, " m")
        self.spin_stock = self._make_dspin(defaults.stock_length_m, 2.0, 12.0, 0.1, 2, " m")
        self.spin_waste = self._make_dspin(defaults.waste_pct, 0.0, 50.0, 1.0, 1, " %")
        for sb in (self.spin_width, self.spin_length, self.spin_peak, self.spin_deck, self.spin_spacing, self.spin_stock, self.spin_waste):
            sb.setMinimumWidth(92)

        self.ft_labels: dict[str, QtWidgets.QLabel] = {}
        dim_rows = [
            ("width", "Width:", self.spin_width),
            ("length", "Cabin Length:", self.spin_length),
            ("peak", "Peak Height:", self.spin_peak),
            ("deck", "Front Deck:", self.spin_deck),
            ("spacing", "Joist Spacing:", self.spin_spacing),
            ("stock", "Bar Length:", self.spin_stock),
        ]
        for key, label, sb in dim_rows:
            row_w = QtWidgets.QWidget()
            row_l = QtWidgets.QHBoxLayout(row_w)
            row_l.setContentsMargins(0, 0, 0, 0)
            row_l.setSpacing(6)
            ft_lbl = QtWidgets.QLabel(f"({m_to_ft(sb.value()):.1f} ft)")
            ft_lbl.setMinimumWidth(58)
            self.ft_labels[key] = ft_lbl
            row_l.addWidget(sb, 1)
            row_l.addWidget(ft_lbl)
            f_dim.addRow(label, row_w)
        f_dim.addRow("Waste:", self.spin_waste)
        left_lay.addWidget(g_dim)

        # Group 2: Unit Rates & Currency
        g_rate = QtWidgets.QGroupBox("Unit Rates && Currency")
        f_rate = QtWidgets.QFormLayout(g_rate)
        f_rate.setContentsMargins(10, 10, 10, 10)
        f_rate.setHorizontalSpacing(8)
        f_rate.setVerticalSpacing(5)

        self.edit_currency = QtWidgets.QLineEdit(defaults.currency)
        self.edit_currency.setMaxLength(8)
        self.edit_currency.setMaximumWidth(84)
        self.edit_currency.textChanged.connect(self._on_inputs_changed)

        self.spin_cpurlin_rate = self._make_dspin(defaults.cpurlin_2x4_rate, 0.0, 100000.0, 5.0, 2)
        self.spin_hollow_rate = self._make_dspin(defaults.hollow_15x3_rate, 0.0, 100000.0, 5.0, 2)
        self.spin_lining_rate = self._make_dspin(defaults.wall_lining_rate_sqft, 0.0, 10000.0, 0.5, 2)
        self.spin_atap_rate = self._make_dspin(defaults.atap_rate_sqft, 0.0, 10000.0, 0.5, 2)
        self.spin_lantai_rate = self._make_dspin(defaults.lantai_rate_sqft, 0.0, 10000.0, 0.5, 2)
        self.spin_pier_rate = self._make_dspin(defaults.pier_rate, 0.0, 10000.0, 5.0, 2)
        self.spin_labour = self._make_dspin(defaults.labour_lump, 0.0, 1000000.0, 500.0, 2)

        f_rate.addRow("Currency:", self.edit_currency)
        f_rate.addRow('2"x4" C-Purlin / bar:', self.spin_cpurlin_rate)
        f_rate.addRow('1.5"x3" Hollow / bar:', self.spin_hollow_rate)
        f_rate.addRow("Wall+Roof / sqft:", self.spin_lining_rate)
        f_rate.addRow("Atap Roof / sqft:", self.spin_atap_rate)
        f_rate.addRow("Lantai / sqft:", self.spin_lantai_rate)
        f_rate.addRow("Pier / pc:", self.spin_pier_rate)
        f_rate.addRow("Labour (lump):", self.spin_labour)
        left_lay.addWidget(g_rate)
        left_lay.addStretch(1)

        scroll.setWidget(left_box)
        split.addWidget(scroll)

        # Right side: 2D Framing Grid + KPI Strip + Itemized BOM Table
        right_col = QtWidgets.QVBoxLayout()
        right_col.setSpacing(8)

        self.grid_canvas = FramingGridWidget()
        right_col.addWidget(self.grid_canvas, 5)

        self.kpi_label = QtWidgets.QLabel("")
        self.kpi_label.setWordWrap(True)
        kpi_font = QtGui.QFont(self.kpi_label.font())
        kpi_font.setBold(True)
        self.kpi_label.setFont(kpi_font)
        right_col.addWidget(self.kpi_label)

        self.aframe_table = QtWidgets.QTableWidget()
        self.aframe_table.setAlternatingRowColors(True)
        self.aframe_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.aframe_table.verticalHeader().setVisible(False)
        right_col.addWidget(self.aframe_table, 5)

        split.addLayout(right_col, 1)
        self.tabs.addTab(tab, "A-Frame && Steel Calculator")

    def _build_project_tab(self) -> None:
        tab = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(tab)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)

        top = QtWidgets.QHBoxLayout()
        self.project_summary_label = QtWidgets.QLabel("No open project.")
        self.project_summary_label.setWordWrap(True)
        btn_refresh = QtWidgets.QPushButton("Refresh from Project")
        btn_refresh.clicked.connect(self.refresh_project_takeoff)
        top.addWidget(self.project_summary_label, 1)
        top.addWidget(btn_refresh)
        lay.addLayout(top)

        self.project_table = QtWidgets.QTableWidget()
        self.project_table.setAlternatingRowColors(True)
        self.project_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.project_table.verticalHeader().setVisible(False)
        lay.addWidget(self.project_table, 1)

        self.tabs.addTab(tab, "Current Project Takeoff")

    # ------------------------------------------------------------------ state & recalc
    def current_spec(self) -> AFrameBomSpec:
        return AFrameBomSpec(
            width_m=self.spin_width.value(),
            length_m=self.spin_length.value(),
            peak_height_m=self.spin_peak.value(),
            deck_depth_m=self.spin_deck.value(),
            joist_spacing_m=self.spin_spacing.value(),
            stock_length_m=self.spin_stock.value(),
            waste_pct=self.spin_waste.value(),
            currency=self.edit_currency.text().strip() or "RM",
            cpurlin_2x4_rate=self.spin_cpurlin_rate.value(),
            hollow_15x3_rate=self.spin_hollow_rate.value(),
            wall_lining_rate_sqft=self.spin_lining_rate.value(),
            atap_rate_sqft=self.spin_atap_rate.value(),
            lantai_rate_sqft=self.spin_lantai_rate.value(),
            pier_rate=self.spin_pier_rate.value(),
            labour_lump=self.spin_labour.value(),
        )

    def active_report(self) -> BomReport:
        if self.tabs.currentIndex() == 1 and self._project_report is not None:
            return self._project_report
        assert self._aframe_report is not None
        return self._aframe_report

    def _on_inputs_changed(self, *_args) -> None:
        self.ft_labels["width"].setText(f"({m_to_ft(self.spin_width.value()):.1f} ft)")
        self.ft_labels["length"].setText(f"({m_to_ft(self.spin_length.value()):.1f} ft)")
        self.ft_labels["peak"].setText(f"({m_to_ft(self.spin_peak.value()):.1f} ft)")
        self.ft_labels["deck"].setText(f"({m_to_ft(self.spin_deck.value()):.1f} ft)")
        self.ft_labels["spacing"].setText(f"({m_to_ft(self.spin_spacing.value()):.1f} ft)")
        self.ft_labels["stock"].setText(f"({m_to_ft(self.spin_stock.value()):.1f} ft)")
        self._recalculate_aframe()
        self.refresh_project_takeoff()
        self._update_grand_total_banner()

    def _recalculate_aframe(self) -> None:
        spec = self.current_spec()
        rep = calculate_aframe_bom(spec)
        self._aframe_report = rep
        self.grid_canvas.set_report(rep)
        _populate_bom_table(self.aframe_table, rep)

        s = rep.summary
        self.kpi_label.setText(
            f"Cabin Floor: {s['footprint_m2']:.1f} m² ({s['footprint_sqft']:.0f} sqft)   ·   "
            f"Deck: {s['deck_area_m2']:.1f} m²   ·   "
            f"Roof/Wall Slope: {s['roof_area_m2']:.1f} m² ({s['roof_area_sqft']:.0f} sqft)   ·   "
            f'2"x4" C-Purlin: {s["cpurlin_2x4_pcs"]} pcs   ·   '
            f'1.5"x3" Hollow: {s["hollow_15x3_pcs"]} pcs   ·   '
            f"Piers: {s['pier_count']}"
        )

    def refresh_project_takeoff(self) -> None:
        spec = self.current_spec()
        rep = calculate_project_bom(self.project, spec=spec)
        self._project_report = rep
        _populate_bom_table(self.project_table, rep)
        s = rep.summary
        if self.project is None:
            self.project_summary_label.setText(
                "No project is currently attached. Open or create a design to inspect a live project takeoff."
            )
        elif not rep.lines:
            self.project_summary_label.setText(
                f"Project '{s.get('project_name', 'Untitled')}' has no buildings or framing components yet. "
                "Draw a building or place an A-Frame / C-Purlin component, then click Refresh."
            )
        else:
            self.project_summary_label.setText(
                f"Project: {s.get('project_name', 'Untitled')}  ·  "
                f"Buildings: {s['building_count']}  ·  "
                f"Design Components: {s['design_model_count']}  ·  "
                f"Floor: {s['footprint_m2']:.1f} m²  ·  "
                f"Roof: {s['roof_area_m2']:.1f} m²  ·  "
                f'2"x4" C-Purlin: {s["cpurlin_2x4_pcs"]} pcs  ·  '
                f'1.5"x3" Hollow: {s["hollow_15x3_pcs"]} pcs'
            )
        self._update_grand_total_banner()

    def _update_grand_total_banner(self) -> None:
        if self._aframe_report is None and self._project_report is None:
            return
        rep = self.active_report()
        cur = rep.currency.strip() or "RM"
        self.grand_total_label.setText(f"Grand Total: {cur} {rep.grand_total:,.2f}")
        mat = float(rep.summary.get("material_total", rep.grand_total))
        lab = float(rep.summary.get("labour_total", 0.0))
        if lab > 0.0:
            self.breakdown_label.setText(
                f"Materials: {cur} {mat:,.2f}  +  Labour & Preliminaries: {cur} {lab:,.2f}"
            )
        else:
            self.breakdown_label.setText(f"Materials only ({len(rep.lines)} line items)")

    def _update_place_buttons(self) -> None:
        keys = _available_aframe_keys()
        has_cb = self._place_callback is not None
        self.btn_place_frame.setVisible(has_cb or "aframe_frame" in keys)
        self.btn_place_cabin.setVisible(has_cb or "aframe_cabin" in keys)

    # ------------------------------------------------------------------ actions
    def _place_design(self, key: str) -> bool:
        spec = self.current_spec()
        params = {
            "width": spec.width_m,
            "length": spec.length_m,
            "peak_height": spec.peak_height_m,
            "deck_depth": spec.deck_depth_m,
            "spacing": spec.joist_spacing_m,
        }
        if self._place_callback is not None:
            res = self._place_callback(key, params)
            self.status_label.setText(f"Placed {key}")
            self.refresh_project_takeoff()
            return bool(res) if res is not None else True

        if self.project is not None and key in _available_aframe_keys():
            from .. import designs
            designs.place_model(self.project, key, (0.0, 0.0, 0.0), values=params)
            self.status_label.setText(f"Placed {key}")
            self.refresh_project_takeoff()
            return True
        return False

    def copy_quote(self) -> str:
        text = self.active_report().to_text()
        cb = QtWidgets.QApplication.clipboard()
        if cb is not None:
            cb.setText(text)
        self.status_label.setText("Quote copied to clipboard")
        return text

    def export_csv(self, path: str | Path | None = None) -> Path | None:
        if path is None:
            picked, _ = QtWidgets.QFileDialog.getSaveFileName(
                self,
                "Export Bill of Materials (CSV)",
                "framing_bom.csv",
                "CSV Files (*.csv);;All Files (*)",
            )
            if not picked:
                return None
            path = picked
        out = self.active_report().write_csv(path)
        self.status_label.setText(f"Saved {out.name}")
        return out

    def export_text(self, path: str | Path | None = None) -> Path | None:
        if path is None:
            picked, _ = QtWidgets.QFileDialog.getSaveFileName(
                self,
                "Export Cost Quote (Text)",
                "framing_quote.txt",
                "Text Files (*.txt);;All Files (*)",
            )
            if not picked:
                return None
            path = picked
        out = self.active_report().write_text(path)
        self.status_label.setText(f"Saved {out.name}")
        return out
