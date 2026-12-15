"""Manual 3D Framing Builder Studio & Interactive 3D Stick-Drawing Tool.

100% offline, deterministic, manual construction — zero AI:
  * Tab 1 — Draw / Place Stick: interactive 3D Point-to-Point beam/rafter/purlin/post
    drawing (click A -> B in the 3D view with live ghost preview & length/pitch readout),
    plus exact XYZ or Length/Pitch/Yaw placement & 1-click Concrete Pier placement.
  * Tab 2 — Pier & Joist Grid: build raised concrete pier foundations, primary bearers,
    perimeter rim beams, cross joists, and optional timber deck planks layer-by-layer.
  * Tab 3 — A-Frame / Roof Frame: build sole plates, paired sloped rafters, collar ties /
    loft beams, ridge beam, and slope-aligned roof purlins/battens layer-by-layer.
  * Tab 4 — Linear & Grid Array: duplicate ANY selected pier, beam, purlin, truss, or
    building in a 1D linear or 2D grid array (by exact spacing or total span).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import manual_framing as mf
from ..modeling import ray_plane_z
from . import theme as th

FRAME_DRAW_MODE = "frame_draw"


def _selected_ids(win: Any) -> tuple[list[int], list[int]]:
    """Return ``(building_ids, model_ids)`` currently selected in *win*."""
    b_ids: list[int] = []
    m_ids: list[int] = []
    if hasattr(win, "_selected_building_ids"):
        try:
            b_ids = [int(i) for i in win._selected_building_ids()]
        except Exception:
            b_ids = []
    elif hasattr(win, "selected_ids"):
        try:
            b_ids = [int(i) for i in win.selected_ids()]
        except Exception:
            b_ids = []
    if hasattr(win, "selected_model_ids"):
        try:
            m_ids = [int(i) for i in win.selected_model_ids()]
        except Exception:
            m_ids = []
    elif hasattr(win, "current_model_id"):
        try:
            mid = win.current_model_id()
            if mid is not None:
                m_ids = [int(mid)]
        except Exception:
            m_ids = []
    return b_ids, m_ids


def _refresh_after_edit(win: Any, *, select_models: list[int] | None = None, msg: str = "") -> None:
    """Refresh 3D view, lists, undo actions, and optional selection cleanly."""
    if hasattr(win, "render_model"):
        win.render_model()
    if hasattr(win, "_refresh_placed_list"):
        win._refresh_placed_list()
    if hasattr(win, "_refresh_scene_tree"):
        win._refresh_scene_tree()
    if hasattr(win, "_update_edit_actions"):
        win._update_edit_actions()
    if select_models and hasattr(win, "_select_model"):
        try:
            win._select_model(int(select_models[-1]), toggle=False)
        except Exception:
            pass
    if hasattr(win, "plotter") and hasattr(win.plotter, "render"):
        try:
            win.plotter.render()
        except Exception:
            pass
    if msg and hasattr(win, "statusBar") and win.statusBar() is not None:
        win.statusBar().showMessage(msg, 8000)


# =========================================================================== Studio Dialog
class ManualFramingDialog(QtWidgets.QDialog):
    """Non-modal studio dialog for manual stick-by-stick 3D structural framing."""

    def __init__(self, win: Any, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent or (win if isinstance(win, QtWidgets.QWidget) else None))
        self.win = win
        self.setWindowTitle("Manual Framing Builder — Stick-by-Stick 3D Construction")
        self.setObjectName("ManualFramingDialog")
        self.setMinimumSize(560, 620)
        self.resize(600, 680)
        self.setWindowFlag(Qt.WindowStaysOnTopHint, False)
        self._last_deck_top_z: float = 0.65

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        # Header
        hdr = QtWidgets.QHBoxLayout()
        title_box = QtWidgets.QVBoxLayout()
        title_box.setSpacing(2)
        title = QtWidgets.QLabel("Manual Framing Builder")
        title.setObjectName("MFTitle")
        subtitle = QtWidgets.QLabel(
            "Build piers, steel/timber joists, decks, rafters & purlins manually · 100% offline · Ctrl+Z undo"
        )
        subtitle.setObjectName("MFSubtitle")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        hdr.addLayout(title_box, 1)

        self.badge_lbl = QtWidgets.QLabel("0 members")
        self.badge_lbl.setObjectName("MFBadge")
        hdr.addWidget(self.badge_lbl, 0, Qt.AlignVCenter)
        root.addLayout(hdr)

        # Tabs
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.setObjectName("MFTabs")
        self.tabs.addTab(self._build_stick_tab(), "1. Draw / Stick")
        self.tabs.addTab(self._build_pier_tab(), "2. Pier & Joist Grid")
        self.tabs.addTab(self._build_aframe_tab(), "3. A-Frame / Roof")
        self.tabs.addTab(self._build_array_tab(), "4. Linear / Grid Array")
        root.addWidget(self.tabs, 1)

        # Status & bottom bar
        self.feedback_lbl = QtWidgets.QLabel("Ready — pick a tab or click 'Draw Beam in 3D' to place members manually.")
        self.feedback_lbl.setObjectName("MFFeedback")
        self.feedback_lbl.setWordWrap(True)
        root.addWidget(self.feedback_lbl)

        foot = QtWidgets.QHBoxLayout()
        self.undo_btn = QtWidgets.QPushButton("Undo Last Step (Ctrl+Z)")
        self.undo_btn.setObjectName("MFSecondaryBtn")
        self.undo_btn.clicked.connect(self._do_undo)
        self.close_btn = QtWidgets.QPushButton("Close")
        self.close_btn.setObjectName("MFSecondaryBtn")
        self.close_btn.clicked.connect(self.close)
        foot.addWidget(self.undo_btn)
        foot.addStretch(1)
        foot.addWidget(self.close_btn)
        root.addLayout(foot)

        self._apply_theme()
        self.refresh_status()

    # ------------------------------------------------------------------ Styling
    def _apply_theme(self) -> None:
        pal = th.palette()
        is_dark = str(getattr(self.win, "theme_name", "dark")) == "dark"
        bg = pal.get("bg", "#141821" if is_dark else "#f5f7fb")
        panel = pal.get("panel", "#1c2230" if is_dark else "#ffffff")
        field = pal.get("field", "#121722" if is_dark else "#f0f3f8")
        text = pal.get("text", "#e8eef8" if is_dark else "#182030")
        muted = pal.get("muted", "#98a6bd" if is_dark else "#5b677a")
        line = pal.get("line", "#2e374a" if is_dark else "#d4dce8")
        accent = pal.get("accent", "#3b82f6")
        on_accent = pal.get("on_accent", "#ffffff")

        self.setStyleSheet(f"""
            QDialog#ManualFramingDialog {{
                background: {bg};
                color: {text};
                font-family: "Segoe UI", sans-serif;
                font-size: 13px;
            }}
            QLabel#MFTitle {{
                font-size: 17px;
                font-weight: 700;
                color: {text};
            }}
            QLabel#MFSubtitle {{
                font-size: 12px;
                color: {muted};
            }}
            QLabel#MFBadge {{
                background: {panel};
                border: 1px solid {line};
                border-radius: 10px;
                padding: 4px 10px;
                font-size: 12px;
                font-weight: 600;
                color: {accent};
            }}
            QLabel#MFFeedback {{
                background: {panel};
                border: 1px solid {line};
                border-radius: 8px;
                padding: 7px 10px;
                font-size: 12px;
                color: {text};
            }}
            QLabel#MFInfo {{
                color: {muted};
                font-size: 12px;
            }}
            QTabWidget#MFTabs::pane {{
                border: 1px solid {line};
                border-radius: 10px;
                background: {panel};
                padding: 6px;
            }}
            QTabBar::tab {{
                background: {field};
                color: {muted};
                border: 1px solid {line};
                border-bottom: none;
                border-top-left-radius: 8px;
                border-top-right-radius: 8px;
                padding: 7px 12px;
                margin-right: 3px;
                font-weight: 600;
                font-size: 12px;
            }}
            QTabBar::tab:selected {{
                background: {panel};
                color: {text};
                border-color: {accent};
            }}
            QGroupBox {{
                border: 1px solid {line};
                border-radius: 8px;
                margin-top: 10px;
                padding: 10px 10px 8px 10px;
                font-weight: 600;
                color: {text};
            }}
            QGroupBox::title {{
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
                color: {muted};
            }}
            QDoubleSpinBox, QSpinBox, QComboBox, QLineEdit {{
                background: {field};
                color: {text};
                border: 1px solid {line};
                border-radius: 6px;
                padding: 4px 8px;
                min-height: 24px;
            }}
            QDoubleSpinBox:focus, QSpinBox:focus, QComboBox:focus, QLineEdit:focus {{
                border-color: {accent};
            }}
            QComboBox QAbstractItemView {{
                background: {panel};
                color: {text};
                selection-background-color: {accent};
                selection-color: {on_accent};
                border: 1px solid {line};
            }}
            QCheckBox {{
                color: {text};
                spacing: 6px;
            }}
            QPushButton#MFPrimaryBtn {{
                background: {accent};
                color: {on_accent};
                border: none;
                border-radius: 8px;
                padding: 8px 14px;
                font-weight: 700;
                font-size: 13px;
            }}
            QPushButton#MFPrimaryBtn:hover {{
                background: {accent};
                opacity: 0.92;
            }}
            QPushButton#MFPrimaryBtn:checked {{
                background: #16a34a;
                color: #ffffff;
            }}
            QPushButton#MFSecondaryBtn {{
                background: {field};
                color: {text};
                border: 1px solid {line};
                border-radius: 7px;
                padding: 6px 12px;
                font-weight: 600;
            }}
            QPushButton#MFSecondaryBtn:hover {{
                border-color: {accent};
            }}
        """)

    # ------------------------------------------------------------------ Helpers
    def _dspin(self, val: float, lo: float, hi: float, step: float = 0.1, suffix: str = " m", decimals: int = 3) -> QtWidgets.QDoubleSpinBox:
        sb = QtWidgets.QDoubleSpinBox()
        sb.setRange(lo, hi)
        sb.setSingleStep(step)
        sb.setDecimals(decimals)
        sb.setValue(val)
        if suffix:
            sb.setSuffix(suffix)
        return sb

    def _profile_combo(self, default_key: str = "timber_beam", include_pier: bool = True) -> QtWidgets.QComboBox:
        cb = QtWidgets.QComboBox()
        for k in mf.PROFILE_ORDER:
            if not include_pier and k == "concrete_pier":
                continue
            cb.addItem(mf.PROFILES[k].label, k)
        idx = cb.findData(default_key)
        if idx >= 0:
            cb.setCurrentIndex(idx)
        return cb

    def _material_combo(self, default_key: str = "timber") -> QtWidgets.QComboBox:
        cb = QtWidgets.QComboBox()
        for k in mf.MATERIAL_ORDER:
            cb.addItem(mf.MATERIALS[k][0], k)
        idx = cb.findData(default_key)
        if idx >= 0:
            cb.setCurrentIndex(idx)
        return cb

    def _scrollable_tab(self, inner: QtWidgets.QWidget) -> QtWidgets.QScrollArea:
        sc = QtWidgets.QScrollArea()
        sc.setWidgetResizable(True)
        sc.setFrameShape(QtWidgets.QFrame.NoFrame)
        sc.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        sc.setWidget(inner)
        return sc

    # ------------------------------------------------------------------ Tab 1: Draw / Place Stick
    def _build_stick_tab(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.setSpacing(10)

        # Interactive 3D draw section
        g_draw = QtWidgets.QGroupBox("Interactive 3D Stick Drawing (Click Point A → Point B)")
        gd = QtWidgets.QVBoxLayout(g_draw)

        self.draw_toggle_btn = QtWidgets.QPushButton("Draw Beam / Rafter in 3D View (Click A → B)")
        self.draw_toggle_btn.setObjectName("MFPrimaryBtn")
        self.draw_toggle_btn.setCheckable(True)
        self.draw_toggle_btn.setCursor(Qt.PointingHandCursor)
        self.draw_toggle_btn.toggled.connect(self._on_draw_toggled)
        gd.addWidget(self.draw_toggle_btn)

        form = QtWidgets.QGridLayout()
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(6)
        self.st_profile = self._profile_combo("cpurlin_2x4", include_pier=True)
        self.st_material = self._material_combo("steel_galv")
        self.st_width = self._dspin(0.050, 0.01, 2.0, 0.01)
        self.st_depth = self._dspin(0.100, 0.01, 2.0, 0.01)
        self.st_work_z = self._dspin(0.0, -50.0, 200.0, 0.1)
        self.st_roll = self._dspin(0.0, -180.0, 180.0, 5.0, suffix="°", decimals=1)
        self.st_profile.currentIndexChanged.connect(self._sync_stick_profile_defaults)

        form.addWidget(QtWidgets.QLabel("Profile:"), 0, 0)
        form.addWidget(self.st_profile, 0, 1)
        form.addWidget(QtWidgets.QLabel("Material:"), 0, 2)
        form.addWidget(self.st_material, 0, 3)
        form.addWidget(QtWidgets.QLabel("Width:"), 1, 0)
        form.addWidget(self.st_width, 1, 1)
        form.addWidget(QtWidgets.QLabel("Depth:"), 1, 2)
        form.addWidget(self.st_depth, 1, 3)
        form.addWidget(QtWidgets.QLabel("Work Z:"), 2, 0)
        form.addWidget(self.st_work_z, 2, 1)
        form.addWidget(QtWidgets.QLabel("Roll:"), 2, 2)
        form.addWidget(self.st_roll, 2, 3)
        gd.addLayout(form)

        opts = QtWidgets.QHBoxLayout()
        self.st_snap3d = QtWidgets.QCheckBox("Snap to existing piers/beams in 3D")
        self.st_snap3d.setChecked(True)
        self.st_chain = QtWidgets.QCheckBox("Chain continuous sticks")
        self.st_chain.setChecked(False)
        opts.addWidget(self.st_snap3d)
        opts.addWidget(self.st_chain)
        gd.addLayout(opts)
        lay.addWidget(g_draw)

        # Exact Manual Placement
        g_exact = QtWidgets.QGroupBox("Exact Manual Coordinates / Angle Placement")
        ge = QtWidgets.QVBoxLayout(g_exact)

        mode_row = QtWidgets.QHBoxLayout()
        self.st_mode_polar = QtWidgets.QRadioButton("Length + Pitch° + Yaw°")
        self.st_mode_pts = QtWidgets.QRadioButton("Start XYZ → End XYZ")
        self.st_mode_polar.setChecked(True)
        self.st_mode_polar.toggled.connect(self._toggle_exact_mode)
        mode_row.addWidget(self.st_mode_polar)
        mode_row.addWidget(self.st_mode_pts)
        mode_row.addStretch(1)
        ge.addLayout(mode_row)

        grid = QtWidgets.QGridLayout()
        self.ex_x0 = self._dspin(0.0, -500.0, 500.0, 0.5)
        self.ex_y0 = self._dspin(0.0, -500.0, 500.0, 0.5)
        self.ex_z0 = self._dspin(0.45, -50.0, 200.0, 0.1)
        grid.addWidget(QtWidgets.QLabel("Start X:"), 0, 0)
        grid.addWidget(self.ex_x0, 0, 1)
        grid.addWidget(QtWidgets.QLabel("Y:"), 0, 2)
        grid.addWidget(self.ex_y0, 0, 3)
        grid.addWidget(QtWidgets.QLabel("Z:"), 0, 4)
        grid.addWidget(self.ex_z0, 0, 5)
        ge.addLayout(grid)

        self.polar_box = QtWidgets.QWidget()
        pl = QtWidgets.QGridLayout(self.polar_box)
        pl.setContentsMargins(0, 0, 0, 0)
        self.ex_len = self._dspin(6.10, 0.05, 100.0, 0.25)
        self.ex_pitch = self._dspin(0.0, -90.0, 90.0, 5.0, suffix="°", decimals=1)
        self.ex_yaw = self._dspin(0.0, -180.0, 180.0, 15.0, suffix="°", decimals=1)
        pl.addWidget(QtWidgets.QLabel("Length:"), 0, 0)
        pl.addWidget(self.ex_len, 0, 1)
        pl.addWidget(QtWidgets.QLabel("Pitch:"), 0, 2)
        pl.addWidget(self.ex_pitch, 0, 3)
        pl.addWidget(QtWidgets.QLabel("Yaw:"), 0, 4)
        pl.addWidget(self.ex_yaw, 0, 5)
        ge.addWidget(self.polar_box)

        self.pts_box = QtWidgets.QWidget()
        ptl = QtWidgets.QGridLayout(self.pts_box)
        ptl.setContentsMargins(0, 0, 0, 0)
        self.ex_x1 = self._dspin(3.05, -500.0, 500.0, 0.5)
        self.ex_y1 = self._dspin(0.0, -500.0, 500.0, 0.5)
        self.ex_z1 = self._dspin(7.25, -50.0, 200.0, 0.25)
        ptl.addWidget(QtWidgets.QLabel("End X:"), 0, 0)
        ptl.addWidget(self.ex_x1, 0, 1)
        ptl.addWidget(QtWidgets.QLabel("Y:"), 0, 2)
        ptl.addWidget(self.ex_y1, 0, 3)
        ptl.addWidget(QtWidgets.QLabel("Z:"), 0, 4)
        ptl.addWidget(self.ex_z1, 0, 5)
        self.pts_box.setVisible(False)
        ge.addWidget(self.pts_box)

        btn_row = QtWidgets.QHBoxLayout()
        self.place_stick_btn = QtWidgets.QPushButton("Place Single Member")
        self.place_stick_btn.setObjectName("MFPrimaryBtn")
        self.place_stick_btn.clicked.connect(self._place_exact_stick)
        self.place_pier_btn = QtWidgets.QPushButton("Place Concrete Pier at Start XY")
        self.place_pier_btn.setObjectName("MFSecondaryBtn")
        self.place_pier_btn.clicked.connect(self._place_single_pier)
        btn_row.addWidget(self.place_stick_btn)
        btn_row.addWidget(self.place_pier_btn)
        ge.addLayout(btn_row)
        lay.addWidget(g_exact)

        lay.addStretch(1)
        return self._scrollable_tab(w)

    # ------------------------------------------------------------------ Tab 2: Pier & Joist Grid
    def _build_pier_tab(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.setSpacing(8)

        g_dim = QtWidgets.QGroupBox("Platform Dimensions & Origin")
        gd = QtWidgets.QGridLayout(g_dim)
        self.pj_ox = self._dspin(0.0, -500.0, 500.0, 1.0)
        self.pj_oy = self._dspin(0.0, -500.0, 500.0, 1.0)
        self.pj_z0 = self._dspin(0.0, -50.0, 200.0, 0.1)
        self.pj_w = self._dspin(6.10, 0.6, 50.0, 0.5)
        self.pj_l = self._dspin(6.10, 0.6, 50.0, 0.5)
        self.pj_pier_h = self._dspin(0.45, 0.10, 4.0, 0.05)
        self.pj_px = self._dspin(1.60, 0.40, 6.0, 0.20)
        self.pj_py = self._dspin(1.60, 0.40, 6.0, 0.20)
        self.pj_jsp = self._dspin(0.61, 0.20, 3.0, 0.10)

        gd.addWidget(QtWidgets.QLabel("Origin X:"), 0, 0); gd.addWidget(self.pj_ox, 0, 1)
        gd.addWidget(QtWidgets.QLabel("Origin Y:"), 0, 2); gd.addWidget(self.pj_oy, 0, 3)
        gd.addWidget(QtWidgets.QLabel("Base Z:"), 0, 4); gd.addWidget(self.pj_z0, 0, 5)
        gd.addWidget(QtWidgets.QLabel("Width (X):"), 1, 0); gd.addWidget(self.pj_w, 1, 1)
        gd.addWidget(QtWidgets.QLabel("Length (Y):"), 1, 2); gd.addWidget(self.pj_l, 1, 3)
        gd.addWidget(QtWidgets.QLabel("Pier H:"), 1, 4); gd.addWidget(self.pj_pier_h, 1, 5)
        gd.addWidget(QtWidgets.QLabel("Pier Sp X:"), 2, 0); gd.addWidget(self.pj_px, 2, 1)
        gd.addWidget(QtWidgets.QLabel("Pier Sp Y:"), 2, 2); gd.addWidget(self.pj_py, 2, 3)
        gd.addWidget(QtWidgets.QLabel("Joist Sp:"), 2, 4); gd.addWidget(self.pj_jsp, 2, 5)
        lay.addWidget(g_dim)

        g_mat = QtWidgets.QGroupBox("Profiles & Materials")
        gm = QtWidgets.QGridLayout(g_mat)
        self.pj_bearer_prof = self._profile_combo("cpurlin_2x4", include_pier=False)
        self.pj_joist_prof = self._profile_combo("hollow_steel", include_pier=False)
        self.pj_mat = self._material_combo("steel_galv")
        self.pj_deck_mat = self._material_combo("timber")
        gm.addWidget(QtWidgets.QLabel("Bearers / Rim:"), 0, 0); gm.addWidget(self.pj_bearer_prof, 0, 1)
        gm.addWidget(QtWidgets.QLabel("Cross Joists:"), 0, 2); gm.addWidget(self.pj_joist_prof, 0, 3)
        gm.addWidget(QtWidgets.QLabel("Frame Material:"), 1, 0); gm.addWidget(self.pj_mat, 1, 1)
        gm.addWidget(QtWidgets.QLabel("Deck Material:"), 1, 2); gm.addWidget(self.pj_deck_mat, 1, 3)
        lay.addWidget(g_mat)

        g_layers = QtWidgets.QGroupBox("Choose Layers to Build Manually")
        gl = QtWidgets.QGridLayout(g_layers)
        self.pj_inc_piers = QtWidgets.QCheckBox("Concrete Piers"); self.pj_inc_piers.setChecked(True)
        self.pj_inc_bearers = QtWidgets.QCheckBox("Primary Bearers"); self.pj_inc_bearers.setChecked(True)
        self.pj_inc_rim = QtWidgets.QCheckBox("Perimeter Rim Beams"); self.pj_inc_rim.setChecked(True)
        self.pj_inc_joists = QtWidgets.QCheckBox("Cross Joists"); self.pj_inc_joists.setChecked(True)
        self.pj_inc_deck = QtWidgets.QCheckBox("Timber Deck Planks"); self.pj_inc_deck.setChecked(False)
        self.pj_separate = QtWidgets.QCheckBox("Place every stick separately (individually editable)")
        self.pj_separate.setChecked(True)
        gl.addWidget(self.pj_inc_piers, 0, 0)
        gl.addWidget(self.pj_inc_bearers, 0, 1)
        gl.addWidget(self.pj_inc_rim, 0, 2)
        gl.addWidget(self.pj_inc_joists, 1, 0)
        gl.addWidget(self.pj_inc_deck, 1, 1)
        gl.addWidget(self.pj_separate, 2, 0, 1, 3)
        lay.addWidget(g_layers)

        self.pj_preview_lbl = QtWidgets.QLabel("")
        self.pj_preview_lbl.setObjectName("MFInfo")
        lay.addWidget(self.pj_preview_lbl)

        for sb in (self.pj_w, self.pj_l, self.pj_pier_h, self.pj_px, self.pj_py, self.pj_jsp):
            sb.valueChanged.connect(self._update_pier_preview)
        for cb in (self.pj_inc_piers, self.pj_inc_bearers, self.pj_inc_rim, self.pj_inc_joists, self.pj_inc_deck):
            cb.toggled.connect(self._update_pier_preview)

        self.build_pier_btn = QtWidgets.QPushButton("Build Pier & Joist Sub-Frame")
        self.build_pier_btn.setObjectName("MFPrimaryBtn")
        self.build_pier_btn.clicked.connect(self._build_pier_frame)
        lay.addWidget(self.build_pier_btn)
        lay.addStretch(1)
        self._update_pier_preview()
        return self._scrollable_tab(w)

    # ------------------------------------------------------------------ Tab 3: A-Frame / Roof Skeleton
    def _build_aframe_tab(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.setSpacing(8)

        g_dim = QtWidgets.QGroupBox("A-Frame / Roof Skeleton Geometry")
        gd = QtWidgets.QGridLayout(g_dim)
        self.af_ox = self._dspin(0.0, -500.0, 500.0, 1.0)
        self.af_oy = self._dspin(0.0, -500.0, 500.0, 1.0)
        self.af_z0 = self._dspin(0.65, -50.0, 200.0, 0.1)
        self.af_span = self._dspin(6.10, 1.0, 40.0, 0.5)
        self.af_len = self._dspin(6.10, 0.8, 50.0, 0.5)
        self.af_peak = self._dspin(6.80, 1.0, 30.0, 0.25)
        self.af_sp = self._dspin(0.80, 0.25, 4.0, 0.10)
        self.af_collar = self._dspin(2.65, 0.5, 20.0, 0.15)
        self.af_purlins = QtWidgets.QSpinBox()
        self.af_purlins.setRange(0, 24)
        self.af_purlins.setValue(5)

        gd.addWidget(QtWidgets.QLabel("Origin X:"), 0, 0); gd.addWidget(self.af_ox, 0, 1)
        gd.addWidget(QtWidgets.QLabel("Origin Y:"), 0, 2); gd.addWidget(self.af_oy, 0, 3)
        gd.addWidget(QtWidgets.QLabel("Deck Z:"), 0, 4); gd.addWidget(self.af_z0, 0, 5)
        gd.addWidget(QtWidgets.QLabel("Span W:"), 1, 0); gd.addWidget(self.af_span, 1, 1)
        gd.addWidget(QtWidgets.QLabel("Run L:"), 1, 2); gd.addWidget(self.af_len, 1, 3)
        gd.addWidget(QtWidgets.QLabel("Peak Rise:"), 1, 4); gd.addWidget(self.af_peak, 1, 5)
        gd.addWidget(QtWidgets.QLabel("Rafter Sp:"), 2, 0); gd.addWidget(self.af_sp, 2, 1)
        gd.addWidget(QtWidgets.QLabel("Collar H:"), 2, 2); gd.addWidget(self.af_collar, 2, 3)
        gd.addWidget(QtWidgets.QLabel("Purlin Rows:"), 2, 4); gd.addWidget(self.af_purlins, 2, 5)

        match_btn = QtWidgets.QPushButton("Match Pier & Joist Deck Top & Position")
        match_btn.setObjectName("MFSecondaryBtn")
        match_btn.clicked.connect(self._match_pier_deck)
        gd.addWidget(match_btn, 3, 0, 1, 6)
        lay.addWidget(g_dim)

        g_mat = QtWidgets.QGroupBox("Profiles & Materials")
        gm = QtWidgets.QGridLayout(g_mat)
        self.af_rafter_prof = self._profile_combo("timber_beam", include_pier=False)
        self.af_purlin_prof = self._profile_combo("timber_beam", include_pier=False)
        self.af_mat = self._material_combo("timber")
        gm.addWidget(QtWidgets.QLabel("Rafters / Ties:"), 0, 0); gm.addWidget(self.af_rafter_prof, 0, 1)
        gm.addWidget(QtWidgets.QLabel("Slope Purlins:"), 0, 2); gm.addWidget(self.af_purlin_prof, 0, 3)
        gm.addWidget(QtWidgets.QLabel("Material:"), 1, 0); gm.addWidget(self.af_mat, 1, 1)
        lay.addWidget(g_mat)

        g_layers = QtWidgets.QGroupBox("Choose Layers to Build Manually")
        gl = QtWidgets.QGridLayout(g_layers)
        self.af_inc_sole = QtWidgets.QCheckBox("Bottom Sole Plates"); self.af_inc_sole.setChecked(True)
        self.af_inc_rafters = QtWidgets.QCheckBox("Paired Sloped Rafters"); self.af_inc_rafters.setChecked(True)
        self.af_inc_collar = QtWidgets.QCheckBox("Collar Ties / Loft Beams"); self.af_inc_collar.setChecked(True)
        self.af_inc_ridge = QtWidgets.QCheckBox("Ridge Beam"); self.af_inc_ridge.setChecked(True)
        self.af_inc_purlins = QtWidgets.QCheckBox("Slope Purlins / Battens"); self.af_inc_purlins.setChecked(True)
        self.af_separate = QtWidgets.QCheckBox("Place every stick separately (individually editable)")
        self.af_separate.setChecked(True)
        gl.addWidget(self.af_inc_sole, 0, 0)
        gl.addWidget(self.af_inc_rafters, 0, 1)
        gl.addWidget(self.af_inc_collar, 0, 2)
        gl.addWidget(self.af_inc_ridge, 1, 0)
        gl.addWidget(self.af_inc_purlins, 1, 1)
        gl.addWidget(self.af_separate, 2, 0, 1, 3)
        lay.addWidget(g_layers)

        self.af_preview_lbl = QtWidgets.QLabel("")
        self.af_preview_lbl.setObjectName("MFInfo")
        lay.addWidget(self.af_preview_lbl)

        for sb in (self.af_span, self.af_len, self.af_peak, self.af_sp, self.af_purlins):
            sb.valueChanged.connect(self._update_aframe_preview)
        for cb in (self.af_inc_sole, self.af_inc_rafters, self.af_inc_collar, self.af_inc_ridge, self.af_inc_purlins):
            cb.toggled.connect(self._update_aframe_preview)

        self.build_af_btn = QtWidgets.QPushButton("Build A-Frame / Roof Skeleton")
        self.build_af_btn.setObjectName("MFPrimaryBtn")
        self.build_af_btn.clicked.connect(self._build_aframe)
        lay.addWidget(self.build_af_btn)
        lay.addStretch(1)
        self._update_aframe_preview()
        return self._scrollable_tab(w)

    # ------------------------------------------------------------------ Tab 4: Linear & Grid Array
    def _build_array_tab(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.setSpacing(10)

        self.ar_sel_lbl = QtWidgets.QLabel("Select any pier, beam, purlin, truss, or building in 3D, then array it.")
        self.ar_sel_lbl.setObjectName("MFInfo")
        self.ar_sel_lbl.setWordWrap(True)
        lay.addWidget(self.ar_sel_lbl)

        presets = QtWidgets.QHBoxLayout()
        for label, c1, s1, c2, s2 in (
            ("Joists Along Y", 10, (0.0, 0.61, 0.0), 1, (0.0, 0.0, 0.0)),
            ("Rafters Along Y", 8, (0.0, 0.80, 0.0), 1, (0.0, 0.0, 0.0)),
            ("Pier Grid 4×4", 4, (1.60, 0.0, 0.0), 4, (0.0, 1.60, 0.0)),
            ("Purlins Up Slope", 5, (0.55, 0.0, 1.20), 1, (0.0, 0.0, 0.0)),
        ):
            b = QtWidgets.QPushButton(label)
            b.setObjectName("MFSecondaryBtn")
            b.clicked.connect(lambda _=False, a=c1, b1=s1, c=c2, d=s2: self._apply_array_preset(a, b1, c, d))
            presets.addWidget(b)
        lay.addLayout(presets)

        mode_row = QtWidgets.QHBoxLayout()
        self.ar_mode_spacing = QtWidgets.QRadioButton("Step Spacing between copies")
        self.ar_mode_span = QtWidgets.QRadioButton("Total Span (auto-divide evenly)")
        self.ar_mode_spacing.setChecked(True)
        mode_row.addWidget(self.ar_mode_spacing)
        mode_row.addWidget(self.ar_mode_span)
        mode_row.addStretch(1)
        lay.addLayout(mode_row)

        g1 = QtWidgets.QGroupBox("Axis 1 (Linear Array)")
        l1 = QtWidgets.QGridLayout(g1)
        self.ar_c1 = QtWidgets.QSpinBox(); self.ar_c1.setRange(1, 100); self.ar_c1.setValue(6)
        self.ar_dx1 = self._dspin(0.0, -200.0, 200.0, 0.25)
        self.ar_dy1 = self._dspin(0.80, -200.0, 200.0, 0.25)
        self.ar_dz1 = self._dspin(0.0, -200.0, 200.0, 0.25)
        l1.addWidget(QtWidgets.QLabel("Total Count:"), 0, 0); l1.addWidget(self.ar_c1, 0, 1)
        l1.addWidget(QtWidgets.QLabel("dX:"), 1, 0); l1.addWidget(self.ar_dx1, 1, 1)
        l1.addWidget(QtWidgets.QLabel("dY:"), 1, 2); l1.addWidget(self.ar_dy1, 1, 3)
        l1.addWidget(QtWidgets.QLabel("dZ:"), 1, 4); l1.addWidget(self.ar_dz1, 1, 5)
        lay.addWidget(g1)

        g2 = QtWidgets.QGroupBox("Axis 2 (Optional 2D Grid — set Count = 1 for 1D)")
        l2 = QtWidgets.QGridLayout(g2)
        self.ar_c2 = QtWidgets.QSpinBox(); self.ar_c2.setRange(1, 50); self.ar_c2.setValue(1)
        self.ar_dx2 = self._dspin(1.60, -200.0, 200.0, 0.25)
        self.ar_dy2 = self._dspin(0.0, -200.0, 200.0, 0.25)
        self.ar_dz2 = self._dspin(0.0, -200.0, 200.0, 0.25)
        l2.addWidget(QtWidgets.QLabel("Grid Count 2:"), 0, 0); l2.addWidget(self.ar_c2, 0, 1)
        l2.addWidget(QtWidgets.QLabel("dX2:"), 1, 0); l2.addWidget(self.ar_dx2, 1, 1)
        l2.addWidget(QtWidgets.QLabel("dY2:"), 1, 2); l2.addWidget(self.ar_dy2, 1, 3)
        l2.addWidget(QtWidgets.QLabel("dZ2:"), 1, 4); l2.addWidget(self.ar_dz2, 1, 5)
        lay.addWidget(g2)

        self.run_array_btn = QtWidgets.QPushButton("Duplicate Selection as Array")
        self.run_array_btn.setObjectName("MFPrimaryBtn")
        self.run_array_btn.clicked.connect(self._run_array)
        lay.addWidget(self.run_array_btn)
        lay.addStretch(1)
        return self._scrollable_tab(w)

    # ------------------------------------------------------------------ Actions
    def current_draw_config(self) -> dict[str, Any]:
        return {
            "profile": str(self.st_profile.currentData() or "timber_beam"),
            "material": str(self.st_material.currentData() or "timber"),
            "width": float(self.st_width.value()),
            "depth": float(self.st_depth.value()),
            "work_z": float(self.st_work_z.value()),
            "roll_deg": float(self.st_roll.value()),
            "snap_3d": bool(self.st_snap3d.isChecked()),
            "chain": bool(self.st_chain.isChecked()),
        }

    def _sync_stick_profile_defaults(self) -> None:
        key = str(self.st_profile.currentData() or "timber_beam")
        prof = mf.PROFILES.get(key)
        if prof is None:
            return
        self.st_width.setValue(prof.default_width)
        self.st_depth.setValue(prof.default_depth)
        idx = self.st_material.findData(prof.default_material)
        if idx >= 0:
            self.st_material.setCurrentIndex(idx)

    def _toggle_exact_mode(self) -> None:
        polar = self.st_mode_polar.isChecked()
        self.polar_box.setVisible(polar)
        self.pts_box.setVisible(not polar)

    def _on_draw_toggled(self, checked: bool) -> None:
        if checked:
            self.draw_toggle_btn.setText("Drawing Active — Click Point A then Point B in 3D (Esc to stop)")
            if hasattr(self.win, "_mf_start_draw"):
                self.win._mf_start_draw(self.current_draw_config())
            self.feedback_lbl.setText(
                "3D Stick Draw active: click Start Point A, then click End Point B in the 3D view. Press Esc to stop."
            )
        else:
            self.draw_toggle_btn.setText("Draw Beam / Rafter in 3D View (Click A → B)")
            if hasattr(self.win, "_mf_stop_draw"):
                self.win._mf_stop_draw()

    def _place_exact_stick(self) -> None:
        cfg = self.current_draw_config()
        p0 = (self.ex_x0.value(), self.ex_y0.value(), self.ex_z0.value())
        try:
            if self.st_mode_polar.isChecked():
                m = mf.place_member_polar(
                    self.win.project, p0,
                    length=self.ex_len.value(),
                    pitch_deg=self.ex_pitch.value(),
                    yaw_deg=self.ex_yaw.value(),
                    profile=cfg["profile"], width=cfg["width"], depth=cfg["depth"],
                    material=cfg["material"], roll_deg=cfg["roll_deg"],
                )
            else:
                p1 = (self.ex_x1.value(), self.ex_y1.value(), self.ex_z1.value())
                m = mf.place_member_between(
                    self.win.project, p0, p1,
                    profile=cfg["profile"], width=cfg["width"], depth=cfg["depth"],
                    material=cfg["material"], roll_deg=cfg["roll_deg"],
                )
            msg = f"Placed {m.name} (Ctrl+Z to undo)."
            _refresh_after_edit(self.win, select_models=[m.id], msg=msg)
            self.feedback_lbl.setText(msg)
            self.refresh_status()
        except Exception as exc:
            self.feedback_lbl.setText(f"Could not place member: {exc}")

    def _place_single_pier(self) -> None:
        try:
            m = mf.place_pier(
                self.win.project,
                x=self.ex_x0.value(),
                y=self.ex_y0.value(),
                z0=self.pj_z0.value(),
                height=self.pj_pier_h.value(),
            )
            msg = f"Placed {m.name} at ({self.ex_x0.value():.2f}, {self.ex_y0.value():.2f})."
            _refresh_after_edit(self.win, select_models=[m.id], msg=msg)
            self.feedback_lbl.setText(msg)
            self.refresh_status()
        except Exception as exc:
            self.feedback_lbl.setText(f"Could not place pier: {exc}")

    def _pier_spec(self) -> mf.PierJoistSpec:
        return mf.PierJoistSpec(
            origin_x=self.pj_ox.value(),
            origin_y=self.pj_oy.value(),
            base_z=self.pj_z0.value(),
            width=self.pj_w.value(),
            length=self.pj_l.value(),
            pier_height=self.pj_pier_h.value(),
            pier_spacing_x=self.pj_px.value(),
            pier_spacing_y=self.pj_py.value(),
            bearer_profile=str(self.pj_bearer_prof.currentData() or "cpurlin_2x4"),
            joist_profile=str(self.pj_joist_prof.currentData() or "hollow_steel"),
            joist_spacing=self.pj_jsp.value(),
            material=str(self.pj_mat.currentData() or "steel_galv"),
            deck_material=str(self.pj_deck_mat.currentData() or "timber"),
            include_piers=self.pj_inc_piers.isChecked(),
            include_bearers=self.pj_inc_bearers.isChecked(),
            include_rim=self.pj_inc_rim.isChecked(),
            include_joists=self.pj_inc_joists.isChecked(),
            include_deck=self.pj_inc_deck.isChecked(),
            separate_parts=self.pj_separate.isChecked(),
        )

    def _update_pier_preview(self) -> None:
        spec = self._pier_spec()
        c = mf.preview_pier_joist_counts(spec)
        self.pj_preview_lbl.setText(
            f"Will place {c['total']} members: {c['piers']} piers · {c['bearers']} bearers · "
            f"{c['rim']} rim · {c['joists']} joists · {c['planks']} planks  (Top Z = {spec.deck_top_z:.2f} m)"
        )

    def _build_pier_frame(self) -> None:
        spec = self._pier_spec()
        res = mf.build_pier_joist_frame(self.win.project, spec)
        self._last_deck_top_z = float(res["deck_top_z"])
        msg = f"Built Pier & Joist Sub-Frame ({res['total']} members · Top Z = {res['deck_top_z']:.2f} m · Ctrl+Z undo)."
        _refresh_after_edit(self.win, select_models=res["model_ids"][-1:] if res["model_ids"] else None, msg=msg)
        self.feedback_lbl.setText(msg)
        self.refresh_status()

    def _match_pier_deck(self) -> None:
        spec = self._pier_spec()
        self.af_ox.setValue(spec.origin_x)
        self.af_oy.setValue(spec.origin_y)
        self.af_z0.setValue(spec.deck_top_z)
        self.af_span.setValue(spec.width)
        self.af_len.setValue(spec.length)
        self.feedback_lbl.setText(f"Aligned A-Frame origin & Deck Z = {spec.deck_top_z:.2f} m to Pier & Joist Grid.")

    def _aframe_spec(self) -> mf.AFrameSkeletonSpec:
        return mf.AFrameSkeletonSpec(
            origin_x=self.af_ox.value(),
            origin_y=self.af_oy.value(),
            base_z=self.af_z0.value(),
            span_width=self.af_span.value(),
            run_length=self.af_len.value(),
            peak_height=self.af_peak.value(),
            rafter_spacing=self.af_sp.value(),
            collar_height=self.af_collar.value(),
            purlin_rows=self.af_purlins.value(),
            rafter_profile=str(self.af_rafter_prof.currentData() or "timber_beam"),
            purlin_profile=str(self.af_purlin_prof.currentData() or "timber_beam"),
            material=str(self.af_mat.currentData() or "timber"),
            include_sole_plates=self.af_inc_sole.isChecked(),
            include_rafters=self.af_inc_rafters.isChecked(),
            include_collar_ties=self.af_inc_collar.isChecked(),
            include_ridge=self.af_inc_ridge.isChecked(),
            include_purlins=self.af_inc_purlins.isChecked(),
            separate_parts=self.af_separate.isChecked(),
        )

    def _update_aframe_preview(self) -> None:
        spec = self._aframe_spec()
        c = mf.preview_aframe_counts(spec)
        self.af_preview_lbl.setText(
            f"Pitch: {spec.pitch_deg:.1f}° · Rafter length: {spec.rafter_length:.2f} m · "
            f"{c['total']} members ({c['rafters']} rafters · {c['collar_ties']} ties · {c['purlins']} purlins)"
        )

    def _build_aframe(self) -> None:
        spec = self._aframe_spec()
        res = mf.build_aframe_skeleton(self.win.project, spec)
        msg = (
            f"Built A-Frame Skeleton ({res['total']} members · pitch {res['pitch_deg']:.1f}° · "
            f"rafter {res['rafter_length']:.2f} m · Ctrl+Z undo)."
        )
        _refresh_after_edit(self.win, select_models=res["model_ids"][-1:] if res["model_ids"] else None, msg=msg)
        self.feedback_lbl.setText(msg)
        self.refresh_status()

    def _apply_array_preset(self, c1: int, s1: tuple, c2: int, s2: tuple) -> None:
        self.ar_c1.setValue(c1)
        self.ar_dx1.setValue(s1[0]); self.ar_dy1.setValue(s1[1]); self.ar_dz1.setValue(s1[2])
        self.ar_c2.setValue(c2)
        self.ar_dx2.setValue(s2[0]); self.ar_dy2.setValue(s2[1]); self.ar_dz2.setValue(s2[2])

    def _run_array(self) -> None:
        b_ids, m_ids = _selected_ids(self.win)
        if not b_ids and not m_ids:
            self.feedback_lbl.setText("Nothing selected — click any pier, beam, purlin, truss, or building first.")
            return
        try:
            res = mf.array_selection(
                self.win.project, b_ids, m_ids,
                count1=self.ar_c1.value(),
                step1=(self.ar_dx1.value(), self.ar_dy1.value(), self.ar_dz1.value()),
                count2=self.ar_c2.value(),
                step2=(self.ar_dx2.value(), self.ar_dy2.value(), self.ar_dz2.value()),
                mode="span" if self.ar_mode_span.isChecked() else "spacing",
            )
            msg = f"Created {res['created']} arrayed copies (Ctrl+Z to undo all at once)."
            _refresh_after_edit(self.win, select_models=res["model_ids"][-1:] if res["model_ids"] else None, msg=msg)
            self.feedback_lbl.setText(msg)
            self.refresh_status()
        except Exception as exc:
            self.feedback_lbl.setText(f"Array failed: {exc}")

    def _do_undo(self) -> None:
        if hasattr(self.win, "undo"):
            self.win.undo()
            self.refresh_status()
            self.feedback_lbl.setText("Undid last framing step.")

    def refresh_status(self) -> None:
        info = mf.frame_summary(self.win.project)
        self.badge_lbl.setText(f"{info['count']} manual members")
        b_ids, m_ids = _selected_ids(self.win)
        if b_ids or m_ids:
            names = [m.name for m in self.win.project.models if m.id in m_ids][:3]
            suffix = f" ({', '.join(names)})" if names else ""
            self.ar_sel_lbl.setText(f"Selected: {len(m_ids)} model(s), {len(b_ids)} building(s){suffix}")
        else:
            self.ar_sel_lbl.setText("Select any pier, beam, purlin, truss, or building in 3D, then click Duplicate.")

    def closeEvent(self, event) -> None:
        if self.draw_toggle_btn.isChecked():
            self.draw_toggle_btn.setChecked(False)
        super().closeEvent(event)


# =========================================================================== Menu Helper
def add_menu_entry(menu: QtWidgets.QMenu, win: Any) -> QtGui.QAction:
    """Add ``Manual Framing Builder…`` to *menu* with shortcut ``Ctrl+Shift+F``."""
    act = menu.addAction("Manual Framing Builder…")
    act.setShortcut(QtGui.QKeySequence("Ctrl+Shift+F"))
    act.triggered.connect(lambda *_: win.open_manual_framing())
    return act


# =========================================================================== MainWindow Mixin
class ManualFramingTools:
    """MainWindow mixin for Manual Framing Studio & interactive 3D point-to-point stick drawing."""

    def open_manual_framing(self) -> ManualFramingDialog:
        """Open (or raise & refresh) the non-modal Manual Framing Builder studio."""
        dlg = getattr(self, "_manual_framing_dialog", None)
        if dlg is None:
            dlg = ManualFramingDialog(self, parent=self)
            self._manual_framing_dialog = dlg
        else:
            dlg._apply_theme()
            dlg.refresh_status()
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()
        return dlg

    def _mf_start_draw(self, config: dict[str, Any]) -> None:
        self._mf_cfg = dict(config)
        self._mf_p0 = None
        self._mf_clear_preview()
        if hasattr(self, "set_mode"):
            self.set_mode(FRAME_DRAW_MODE)
        if hasattr(self, "_hint"):
            prof = mf.PROFILES.get(config.get("profile", "timber_beam"), mf.PROFILES["timber_beam"])
            self._hint(
                f"Manual Frame ({prof.label}): click Start Point A in 3D (snaps to piers/beams or Z={config.get('work_z', 0.0):.2f} m) · Esc to finish"
            )

    def _mf_stop_draw(self) -> None:
        self._mf_p0 = None
        self._mf_clear_preview()
        if getattr(self, "click_mode", None) == FRAME_DRAW_MODE and hasattr(self, "set_mode"):
            self.set_mode("select")
        dlg = getattr(self, "_manual_framing_dialog", None)
        if dlg is not None and dlg.draw_toggle_btn.isChecked():
            dlg.draw_toggle_btn.blockSignals(True)
            dlg.draw_toggle_btn.setChecked(False)
            dlg.draw_toggle_btn.setText("Draw Beam / Rafter in 3D View (Click A → B)")
            dlg.draw_toggle_btn.blockSignals(False)

    def _mf_clear_preview(self) -> None:
        plotter = getattr(self, "plotter", None)
        if plotter is not None:
            try:
                plotter.remove_actor("mf_preview", render=False)
            except Exception:
                pass

    def _mf_pick_3d_point(self, x: int, y: int) -> np.ndarray | None:
        cfg = getattr(self, "_mf_cfg", {})
        if cfg.get("snap_3d", True) and getattr(self, "model_actors", None):
            hit = self._pick(x, y, self.model_actors)
            if hit is not None:
                return np.asarray(hit[2], dtype=float)
        o, d = self._display_ray(x, y)
        work_z = float(cfg.get("work_z", 0.0))
        if work_z == 0.0 and hasattr(self, "project"):
            work_z = float(self.project.ground_z())
        pt = ray_plane_z(o, d, work_z)
        if pt is None:
            return None
        pt = np.asarray(pt, dtype=float)
        if hasattr(self, "_snap_xy"):
            snapped = self._snap_xy(pt[:2])
            pt[0], pt[1] = float(snapped[0]), float(snapped[1])
        return pt

    def _mf_mouse_move(self, x: int, y: int) -> bool:
        if getattr(self, "click_mode", None) != FRAME_DRAW_MODE:
            return False
        p0 = getattr(self, "_mf_p0", None)
        if p0 is None:
            return True
        p1 = self._mf_pick_3d_point(x, y)
        if p1 is None:
            return True
        d = p1 - p0
        length = float(np.linalg.norm(d))
        if length < 0.02:
            return True
        horiz = math.hypot(float(d[0]), float(d[1]))
        pitch = math.degrees(math.atan2(float(d[2]), horiz))
        try:
            import pyvista as pv
            line = pv.Line(tuple(p0), tuple(p1))
            self.plotter.add_mesh(
                line, color="#38bdf8", line_width=4, lighting=False,
                pickable=False, name="mf_preview", reset_camera=False,
            )
            self.plotter.render()
        except Exception:
            pass
        if hasattr(self, "_hint"):
            self._hint(
                f"Click End Point B · Length {length:.2f} m · Pitch {pitch:.1f}° · "
                f"End ({p1[0]:.2f}, {p1[1]:.2f}, {p1[2]:.2f}) · Esc cancels"
            )
        return True

    def _mf_click(self, x: int, y: int, _ctrl: bool = False) -> bool:
        if getattr(self, "click_mode", None) != FRAME_DRAW_MODE:
            return False
        pt = self._mf_pick_3d_point(x, y)
        if pt is None:
            return True
        dlg = getattr(self, "_manual_framing_dialog", None)
        if dlg is not None:
            self._mf_cfg = dlg.current_draw_config()
        cfg = getattr(self, "_mf_cfg", {})

        p0 = getattr(self, "_mf_p0", None)
        if p0 is None:
            self._mf_p0 = pt
            if hasattr(self, "_hint"):
                self._hint(
                    f"Start A set at ({pt[0]:.2f}, {pt[1]:.2f}, {pt[2]:.2f}) — move mouse and click End Point B"
                )
            return True

        # Second click: place the real 3D structural member!
        self._mf_clear_preview()
        try:
            m = mf.place_member_between(
                self.project, p0, pt,
                profile=cfg.get("profile", "timber_beam"),
                width=cfg.get("width"),
                depth=cfg.get("depth"),
                material=cfg.get("material", "timber"),
                roll_deg=float(cfg.get("roll_deg", 0.0)),
            )
            length = float(np.linalg.norm(pt - p0))
            msg = f"Placed {m.name} ({length:.2f} m) · Ctrl+Z to undo"
            _refresh_after_edit(self, select_models=[m.id], msg=msg)
            if dlg is not None:
                dlg.feedback_lbl.setText(msg)
                dlg.refresh_status()
            self._mf_p0 = pt if cfg.get("chain", False) else None
        except ValueError as exc:
            if hasattr(self, "_hint"):
                self._hint(str(exc))
            self._mf_p0 = None
        return True
