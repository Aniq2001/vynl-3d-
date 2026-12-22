"""Smart Automation Hub UI & MainWindow Mixin (100% Offline · Zero AI).

Provides:
- ``SmartAutomationDialog``: searchable, categorized 1-click automation hub with
  inline mini-parameters, Featured Client-Ready Pipeline banner, and live run log.
- ``SmartAutomationTools``: MainWindow mixin (prefix ``_sa_``, zero method clashes)
  connecting automations to the live 3D view, Undo, BOM dialog, and Golden Hour Present.
- ``add_menu_entry(menu, win)``: menu registration helper (``Ctrl+Shift+A``).
"""
from __future__ import annotations

from typing import Any

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import smart_automation as sa
from . import theme as th


def _theme_palette(win: Any = None) -> dict[str, str]:
    name = getattr(win, "theme_name", "light") if win is not None else "light"
    try:
        return th.palette(name)
    except Exception:
        return {
            "bg": "#f5f7fa",
            "panel": "#ffffff",
            "field": "#f0f3f7",
            "line": "#d8dee8",
            "text": "#1b2430",
            "muted": "#5d6b7d",
            "accent": "#2563eb",
            "accent_soft": "#e5effd",
            "accent_text": "#1d4ed8",
            "on_accent": "#ffffff",
        }


class _AutomationCard(QtWidgets.QFrame):
    """Single clickable card for one Smart Automation with optional inline controls."""

    runRequested = QtCore.Signal(str, dict)

    def __init__(self, spec: sa.AutomationSpec, pal: dict[str, str], parent=None):
        super().__init__(parent)
        self.spec = spec
        self._controls: dict[str, QtWidgets.QWidget] = {}
        self.setObjectName("AutoCard")
        self.setAttribute(Qt.WA_StyledBackground, True)

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(13, 11, 13, 11)
        lay.setSpacing(7)

        # Header row: icon + title + category badge + Run button
        head = QtWidgets.QHBoxLayout()
        head.setSpacing(8)

        ico_lbl = QtWidgets.QLabel()
        ico_lbl.setFixedSize(26, 26)
        ico_lbl.setAlignment(Qt.AlignCenter)
        ico_lbl.setObjectName("AutoIconBadge")
        ico = th.icon(spec.icon, pal.get("accent_text", pal.get("accent", "#2563eb")), 16)
        if not ico.isNull():
            ico_lbl.setPixmap(ico.pixmap(16, 16))
        else:
            ico_lbl.setText("⚡")
        head.addWidget(ico_lbl)

        title_col = QtWidgets.QVBoxLayout()
        title_col.setSpacing(1)
        title_lbl = QtWidgets.QLabel(spec.title)
        title_lbl.setObjectName("AutoCardTitle")
        cat_lbl = QtWidgets.QLabel(spec.category)
        cat_lbl.setObjectName("AutoCardCat")
        title_col.addWidget(title_lbl)
        title_col.addWidget(cat_lbl)
        head.addLayout(title_col, 1)

        self.run_btn = QtWidgets.QPushButton("Run")
        self.run_btn.setObjectName("AutoRunBtn")
        self.run_btn.setCursor(Qt.PointingHandCursor)
        self.run_btn.setFixedHeight(28)
        self.run_btn.setMinimumWidth(62)
        self.run_btn.clicked.connect(self._emit_run)
        head.addWidget(self.run_btn)
        lay.addLayout(head)

        desc = QtWidgets.QLabel(spec.summary)
        desc.setObjectName("AutoCardDesc")
        desc.setWordWrap(True)
        lay.addWidget(desc)

        # Optional inline mini-parameters
        param_row = self._build_params(spec)
        if param_row is not None:
            lay.addLayout(param_row)

    def _build_params(self, spec: sa.AutomationSpec) -> QtWidgets.QHBoxLayout | None:
        if not spec.params:
            return None
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(8)
        row.setContentsMargins(0, 2, 0, 0)

        def _lbl(text: str) -> QtWidgets.QLabel:
            w = QtWidgets.QLabel(text)
            w.setObjectName("AutoParamLbl")
            return w

        if spec.key == "auto_floorplan":
            from .. import auto_floorplan as afp

            wrap = QtWidgets.QVBoxLayout()
            wrap.setSpacing(4)
            wrap.setContentsMargins(0, 2, 0, 0)

            r1 = QtWidgets.QHBoxLayout()
            r1.setSpacing(6)
            r1.addWidget(_lbl("Preset:"))
            cb = QtWidgets.QComboBox()
            cb.addItems(list(afp.PRESETS.keys()))
            cur_preset = str(spec.params.get("preset", afp.DEFAULT_PRESET))
            idx = cb.findText(cur_preset)
            if idx >= 0:
                cb.setCurrentIndex(idx)
            self._controls["preset"] = cb
            r1.addWidget(cb, 1)

            r1.addWidget(_lbl("Floors:"))
            fl = QtWidgets.QSpinBox()
            fl.setRange(1, 3)
            fl.setValue(int(spec.params.get("floors", 1)))
            self._controls["floors"] = fl
            r1.addWidget(fl)
            wrap.addLayout(r1)

            r2 = QtWidgets.QHBoxLayout()
            r2.setSpacing(6)
            r2.addWidget(_lbl("W:"))
            sw = QtWidgets.QDoubleSpinBox()
            sw.setRange(4.5, 40.0)
            sw.setSingleStep(0.5)
            sw.setDecimals(1)
            sw.setSuffix(" m")
            sw.setValue(float(spec.params.get("width_m", 12.0)))
            self._controls["width_m"] = sw
            r2.addWidget(sw)

            r2.addWidget(_lbl("D:"))
            sd = QtWidgets.QDoubleSpinBox()
            sd.setRange(4.0, 40.0)
            sd.setSingleStep(0.5)
            sd.setDecimals(1)
            sd.setSuffix(" m")
            sd.setValue(float(spec.params.get("depth_m", 10.0)))
            self._controls["depth_m"] = sd
            r2.addWidget(sd)

            chk = QtWidgets.QCheckBox("Doors & Windows")
            chk.setChecked(bool(spec.params.get("add_openings", True)))
            self._controls["add_openings"] = chk
            r2.addWidget(chk)
            r2.addStretch(1)
            wrap.addLayout(r2)

            def _sync_preset_size(name: str):
                info = afp.PRESETS.get(name)
                if info:
                    sw.setValue(float(info["width_m"]))
                    sd.setValue(float(info["depth_m"]))

            cb.currentTextChanged.connect(_sync_preset_size)
            return wrap

        if spec.key == "align_space":
            row.addWidget(_lbl("Gap:"))
            sp = QtWidgets.QDoubleSpinBox()
            sp.setRange(0.0, 50.0)
            sp.setSingleStep(0.5)
            sp.setDecimals(1)
            sp.setSuffix(" m")
            sp.setValue(float(spec.params.get("gap_m", 2.0)))
            self._controls["gap_m"] = sp
            row.addWidget(sp)

            row.addWidget(_lbl("Axis:"))
            cb = QtWidgets.QComboBox()
            cb.addItems(["Auto", "X", "Y"])
            self._controls["axis"] = cb
            row.addWidget(cb)
            row.addStretch(1)
            return row

        if spec.key == "linear_array":
            row.addWidget(_lbl("Copies:"))
            cnt = QtWidgets.QSpinBox()
            cnt.setRange(2, 30)
            cnt.setValue(int(spec.params.get("count", 4)))
            self._controls["count"] = cnt
            row.addWidget(cnt)

            row.addWidget(_lbl("Step:"))
            sp = QtWidgets.QDoubleSpinBox()
            sp.setRange(0.2, 100.0)
            sp.setSingleStep(0.5)
            sp.setDecimals(1)
            sp.setSuffix(" m")
            sp.setValue(float(spec.params.get("spacing_m", 3.0)))
            self._controls["spacing_m"] = sp
            row.addWidget(sp)

            cb = QtWidgets.QComboBox()
            cb.addItems(["X", "Y", "Z"])
            self._controls["axis"] = cb
            row.addWidget(cb)
            row.addStretch(1)
            return row

        if spec.key == "auto_roof":
            row.addWidget(_lbl("Style:"))
            cb = QtWidgets.QComboBox()
            cb.addItems(["Gable", "Hip", "Shed", "Pyramid"])
            self._controls["roof_kind"] = cb
            row.addWidget(cb)

            row.addWidget(_lbl("Pitch:"))
            sp = QtWidgets.QDoubleSpinBox()
            sp.setRange(5.0, 55.0)
            sp.setSingleStep(5.0)
            sp.setDecimals(0)
            sp.setSuffix("°")
            sp.setValue(float(spec.params.get("pitch_deg", 25.0)))
            self._controls["pitch_deg"] = sp
            row.addWidget(sp)
            row.addStretch(1)
            return row

        if spec.key == "square_outlines":
            row.addWidget(_lbl("Snap tolerance:"))
            sp = QtWidgets.QDoubleSpinBox()
            sp.setRange(1.0, 15.0)
            sp.setSingleStep(1.0)
            sp.setDecimals(0)
            sp.setSuffix("°")
            sp.setValue(float(spec.params.get("angle_tol_deg", 6.0)))
            self._controls["angle_tol_deg"] = sp
            row.addWidget(sp)
            row.addStretch(1)
            return row

        if spec.key == "level_heights":
            row.addWidget(_lbl("Step:"))
            sp = QtWidgets.QDoubleSpinBox()
            sp.setRange(0.1, 5.0)
            sp.setSingleStep(0.1)
            sp.setDecimals(2)
            sp.setSuffix(" m")
            sp.setValue(float(spec.params.get("increment_m", 0.5)))
            self._controls["increment_m"] = sp
            row.addWidget(sp)
            row.addStretch(1)
            return row

        if spec.key == "auto_showcase":
            row.addWidget(_lbl("Currency:"))
            cb = QtWidgets.QComboBox()
            cb.addItems(["RM", "USD", "SGD", "AED", "EUR"])
            self._controls["currency"] = cb
            row.addWidget(cb)

            chk = QtWidgets.QCheckBox("Overwrite existing")
            self._controls["overwrite"] = chk
            row.addWidget(chk)
            row.addStretch(1)
            return row

        return None

    def current_params(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(self.spec.params)
        for k, w in self._controls.items():
            if isinstance(w, (QtWidgets.QDoubleSpinBox, QtWidgets.QSpinBox)):
                out[k] = w.value()
            elif isinstance(w, QtWidgets.QComboBox):
                val = w.currentText()
                out[k] = val.lower() if k in ("axis", "roof_kind") else val
            elif isinstance(w, QtWidgets.QCheckBox):
                out[k] = w.isChecked()
        return out

    def _emit_run(self) -> None:
        self.runRequested.emit(self.spec.key, self.current_params())


class SmartAutomationDialog(QtWidgets.QDialog):
    """Searchable, categorized 1-click Smart Automations Hub (Zero AI · 100% Offline)."""

    def __init__(self, win: Any, parent: QtWidgets.QWidget | None = None, initial_search: str = ""):
        super().__init__(parent or (win if isinstance(win, QtWidgets.QWidget) else None))
        self._win = win
        self._active_category = "All"
        self._cards: list[_AutomationCard] = []

        self.setWindowTitle("Smart Automations — PostTerra SketchMapper")
        self.setMinimumSize(820, 600)
        self.resize(920, 680)
        f = QtGui.QFont("Segoe UI", 9)
        f.setStyleHint(QtGui.QFont.SansSerif)
        self.setFont(f)

        self._pal = _theme_palette(win)
        self._build_ui()
        self._apply_styles()
        self._refresh_scope_badge()
        if initial_search and hasattr(self, "search_edit"):
            self.search_edit.setText(str(initial_search))
        self._apply_filter()

    def _build_ui(self) -> None:
        pal = self._pal
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 14)
        root.setSpacing(12)

        # ---- Header ----
        head = QtWidgets.QHBoxLayout()
        head.setSpacing(10)

        title_col = QtWidgets.QVBoxLayout()
        title_col.setSpacing(2)
        t_row = QtWidgets.QHBoxLayout()
        t_row.setSpacing(8)
        title_lbl = QtWidgets.QLabel("Smart Automations")
        title_lbl.setObjectName("HubTitle")
        offline_pill = QtWidgets.QLabel("100% Offline · Zero AI")
        offline_pill.setObjectName("HubBadge")
        t_row.addWidget(title_lbl)
        t_row.addWidget(offline_pill)
        t_row.addStretch(1)
        title_col.addLayout(t_row)

        sub_lbl = QtWidgets.QLabel(
            "One-click deterministic automations for layout, roofing, framing, cleanup, and 3D client presentation."
        )
        sub_lbl.setObjectName("HubSub")
        title_col.addWidget(sub_lbl)
        head.addLayout(title_col, 1)

        self.scope_badge = QtWidgets.QLabel("Whole scene")
        self.scope_badge.setObjectName("HubScope")
        head.addWidget(self.scope_badge, 0, Qt.AlignTop)
        root.addLayout(head)

        # ---- Featured Hero Pipeline Banner ----
        hero = QtWidgets.QFrame()
        hero.setObjectName("HubHero")
        hero.setAttribute(Qt.WA_StyledBackground, True)
        h_lay = QtWidgets.QHBoxLayout(hero)
        h_lay.setContentsMargins(14, 12, 14, 12)
        h_lay.setSpacing(12)

        hero_ico = QtWidgets.QLabel()
        hero_ico.setFixedSize(36, 36)
        hero_ico.setAlignment(Qt.AlignCenter)
        hero_ico.setObjectName("HubHeroIcon")
        ico = th.icon("sparkles", pal.get("on_accent", "#ffffff"), 20)
        if not ico.isNull():
            hero_ico.setPixmap(ico.pixmap(20, 20))
        else:
            hero_ico.setText("✨")
        h_lay.addWidget(hero_ico)

        hero_txt = QtWidgets.QVBoxLayout()
        hero_txt.setSpacing(2)
        ht = QtWidgets.QLabel("One-Click Full Client-Ready Pipeline")
        ht.setObjectName("HubHeroTitle")
        hs = QtWidgets.QLabel(
            "Automatically audits project → squares outlines → snaps to ground → assigns Build Stages → populates Property Cards → creates 4 Camera Scenes."
        )
        hs.setObjectName("HubHeroDesc")
        hs.setWordWrap(True)
        hero_txt.addWidget(ht)
        hero_txt.addWidget(hs)
        h_lay.addLayout(hero_txt, 1)

        self.pipeline_btn = QtWidgets.QPushButton("Run Pipeline")
        self.pipeline_btn.setObjectName("HubHeroBtn")
        self.pipeline_btn.setCursor(Qt.PointingHandCursor)
        self.pipeline_btn.setFixedHeight(34)
        self.pipeline_btn.setMinimumWidth(116)
        self.pipeline_btn.clicked.connect(lambda: self._execute("client_ready_pipeline", {}))
        h_lay.addWidget(self.pipeline_btn)
        root.addWidget(hero)

        # ---- Category Chips + Search ----
        filt = QtWidgets.QHBoxLayout()
        filt.setSpacing(6)
        self.cat_btns: dict[str, QtWidgets.QToolButton] = {}
        for cat in sa.CATEGORIES:
            b = QtWidgets.QToolButton()
            b.setObjectName("HubCatBtn")
            b.setText(cat.replace("&", "&&"))
            b.setCheckable(True)
            b.setChecked(cat == "All")
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _c=False, c=cat: self._select_category(c))
            filt.addWidget(b)
            self.cat_btns[cat] = b

        filt.addStretch(1)
        self.search_edit = QtWidgets.QLineEdit()
        self.search_edit.setObjectName("HubSearch")
        self.search_edit.setPlaceholderText("Filter automations…")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.setFixedWidth(190)
        self.search_edit.textChanged.connect(lambda *_: self._apply_filter())
        filt.addWidget(self.search_edit)
        root.addLayout(filt)

        # ---- Scrollable 2-Column Grid of Automation Cards ----
        scroll = QtWidgets.QScrollArea()
        scroll.setObjectName("HubScroll")
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)

        grid_host = QtWidgets.QWidget()
        grid_host.setObjectName("HubGridHost")
        self._grid = QtWidgets.QGridLayout(grid_host)
        self._grid.setContentsMargins(0, 2, 4, 4)
        self._grid.setHorizontalSpacing(10)
        self._grid.setVerticalSpacing(10)

        for spec in sa.AUTOMATIONS:
            if spec.featured:
                continue
            card = _AutomationCard(spec, pal, grid_host)
            card.runRequested.connect(self._execute)
            self._cards.append(card)

        scroll.setWidget(grid_host)
        root.addWidget(scroll, 1)

        # ---- Activity Log + Footer ----
        self.log_box = QtWidgets.QPlainTextEdit()
        self.log_box.setObjectName("HubLog")
        self.log_box.setReadOnly(True)
        self.log_box.setFixedHeight(78)
        self.log_box.setPlaceholderText("Click Run on any automation to execute it immediately (every edit is undo-safe).")
        root.addWidget(self.log_box)

        foot = QtWidgets.QHBoxLayout()
        foot.setSpacing(8)
        self.undo_btn = QtWidgets.QPushButton("Undo Last")
        self.undo_btn.setObjectName("HubFootBtn")
        self.undo_btn.setCursor(Qt.PointingHandCursor)
        self.undo_btn.clicked.connect(self._on_undo)
        foot.addWidget(self.undo_btn)
        foot.addStretch(1)

        close_btn = QtWidgets.QPushButton("Close")
        close_btn.setObjectName("HubFootBtn")
        close_btn.setCursor(Qt.PointingHandCursor)
        close_btn.clicked.connect(self.accept)
        foot.addWidget(close_btn)
        root.addLayout(foot)

    def _apply_styles(self) -> None:
        p = self._pal
        bg = p.get("bg", "#f5f7fa")
        panel = p.get("panel", "#ffffff")
        field = p.get("field", "#f0f3f7")
        line = p.get("line", "#d8dee8")
        text = p.get("text", "#1b2430")
        muted = p.get("muted", "#5d6b7d")
        accent = p.get("accent", "#2563eb")
        accent_soft = p.get("accent_soft", "#e5effd")
        accent_text = p.get("accent_text", "#1d4ed8")
        on_accent = p.get("on_accent", "#ffffff")

        self.setStyleSheet(
            f"""
            QDialog {{
                background: {bg};
                color: {text};
                font-family: "Segoe UI", "Inter", sans-serif;
            }}
            QLabel#HubTitle {{
                font-size: 18px;
                font-weight: 700;
                color: {text};
            }}
            QLabel#HubSub {{
                font-size: 12px;
                color: {muted};
            }}
            QLabel#HubBadge {{
                background: {accent_soft};
                color: {accent_text};
                border-radius: 9px;
                padding: 2px 9px;
                font-size: 10.5px;
                font-weight: 700;
            }}
            QLabel#HubScope {{
                background: {panel};
                border: 1px solid {line};
                color: {muted};
                border-radius: 9px;
                padding: 4px 10px;
                font-size: 11px;
                font-weight: 600;
            }}
            QFrame#HubHero {{
                background: {accent_soft};
                border: 1px solid {accent};
                border-radius: 12px;
            }}
            QLabel#HubHeroIcon {{
                background: {accent};
                color: {on_accent};
                border-radius: 10px;
            }}
            QLabel#HubHeroTitle {{
                font-size: 13.5px;
                font-weight: 700;
                color: {text};
            }}
            QLabel#HubHeroDesc {{
                font-size: 11.5px;
                color: {muted};
            }}
            QPushButton#HubHeroBtn {{
                background: {accent};
                color: {on_accent};
                border: none;
                border-radius: 8px;
                font-size: 12px;
                font-weight: 700;
                padding: 0 14px;
            }}
            QPushButton#HubHeroBtn:hover {{
                background: {p.get("accent_hover", accent)};
            }}
            QToolButton#HubCatBtn {{
                background: {panel};
                color: {muted};
                border: 1px solid {line};
                border-radius: 12px;
                padding: 4px 11px;
                font-size: 11.5px;
                font-weight: 600;
            }}
            QToolButton#HubCatBtn:checked {{
                background: {accent};
                color: {on_accent};
                border-color: {accent};
            }}
            QLineEdit#HubSearch {{
                background: {panel};
                color: {text};
                border: 1px solid {line};
                border-radius: 12px;
                padding: 4px 10px;
                font-size: 11.5px;
            }}
            QScrollArea#HubScroll, QWidget#HubGridHost {{
                background: transparent;
            }}
            QFrame#AutoCard {{
                background: {panel};
                border: 1px solid {line};
                border-radius: 11px;
            }}
            QFrame#AutoCard:hover {{
                border-color: {accent};
            }}
            QLabel#AutoIconBadge {{
                background: {accent_soft};
                border-radius: 7px;
            }}
            QLabel#AutoCardTitle {{
                font-size: 12.5px;
                font-weight: 700;
                color: {text};
            }}
            QLabel#AutoCardCat {{
                font-size: 10px;
                color: {muted};
            }}
            QLabel#AutoCardDesc {{
                font-size: 11.5px;
                color: {muted};
            }}
            QLabel#AutoParamLbl {{
                font-size: 11px;
                color: {muted};
            }}
            QPushButton#AutoRunBtn {{
                background: {accent_soft};
                color: {accent_text};
                border: 1px solid {accent};
                border-radius: 7px;
                font-size: 11.5px;
                font-weight: 700;
                padding: 0 12px;
            }}
            QPushButton#AutoRunBtn:hover {{
                background: {accent};
                color: {on_accent};
            }}
            QPlainTextEdit#HubLog {{
                background: {field};
                color: {text};
                border: 1px solid {line};
                border-radius: 9px;
                font-size: 11px;
                padding: 5px 8px;
            }}
            QPushButton#HubFootBtn {{
                background: {panel};
                color: {text};
                border: 1px solid {line};
                border-radius: 8px;
                padding: 6px 14px;
                font-size: 12px;
                font-weight: 600;
            }}
            QSpinBox, QDoubleSpinBox, QComboBox {{
                background: {field};
                color: {text};
                border: 1px solid {line};
                border-radius: 6px;
                padding: 2px 6px;
                font-size: 11px;
            }}
            QCheckBox {{
                color: {text};
                font-size: 11px;
            }}
            """
        )

    def _select_category(self, category: str) -> None:
        self._active_category = category
        for cat, btn in self.cat_btns.items():
            btn.setChecked(cat == category)
        self._apply_filter()

    def _apply_filter(self) -> None:
        query = self.search_edit.text().strip().lower()
        # Clear grid slots without deleting card widgets
        while self._grid.count():
            self._grid.takeAt(0)

        visible_cards = []
        for card in self._cards:
            cat_ok = self._active_category == "All" or card.spec.category == self._active_category
            text_ok = (
                not query
                or query in card.spec.title.lower()
                or query in card.spec.summary.lower()
                or query in card.spec.category.lower()
            )
            show = cat_ok and text_ok
            card.setVisible(show)
            if show:
                visible_cards.append(card)

        for r in range(self._grid.rowCount()):
            self._grid.setRowStretch(r, 0)
        for idx, card in enumerate(visible_cards):
            self._grid.addWidget(card, idx // 2, idx % 2)
        self._grid.setRowStretch((len(visible_cards) + 1) // 2, 1)
        self._grid.setColumnStretch(0, 1)
        self._grid.setColumnStretch(1, 1)

    def _refresh_scope_badge(self) -> None:
        bids, mids = self._current_selection()
        prj = getattr(self._win, "project", None)
        nb = len(getattr(prj, "buildings", ())) if prj is not None else 0
        nm = len(getattr(prj, "models", ())) if prj is not None else 0
        if bids or mids:
            self.scope_badge.setText(f"Selection: {len(bids)} bldg · {len(mids)} model")
        else:
            self.scope_badge.setText(f"Whole scene: {nb} bldg · {nm} model")
        can_undo = bool(getattr(prj, "can_undo", False)) if prj is not None else False
        self.undo_btn.setEnabled(can_undo)

    def _current_selection(self) -> tuple[list[int], list[int]]:
        if self._win is not None and hasattr(self._win, "_selection"):
            try:
                bids, mids = self._win._selection()
                return list(bids), list(mids)
            except Exception:
                pass
        return [], []

    def _execute(self, key: str, params: dict[str, Any]) -> None:
        if self._win is not None and hasattr(self._win, "_sa_run_automation"):
            res = self._win._sa_run_automation(key, params)
        else:
            prj = getattr(self._win, "project", None)
            bids, mids = self._current_selection()
            res = sa.run_automation(key, prj, selected_bids=bids, selected_mids=mids, **(params or {}))

        lines = [f"⚡ {res.title}: {res.summary}"]
        for d in res.details[:6]:
            lines.append(f"    {d}")
        self.log_box.appendPlainText("\n".join(lines))
        sb = self.log_box.verticalScrollBar()
        sb.setValue(sb.maximum())
        self._refresh_scope_badge()

        # If launching Golden Hour Present or Plan+3D floor plan, close the modal hub so the user sees it immediately
        if res.open_dialog in ("present_golden", "plan_3d"):
            self.accept()

    def _on_undo(self) -> None:
        if self._win is not None and hasattr(self._win, "undo"):
            self._win.undo()
            self.log_box.appendPlainText("↩ Undid last change.")
            self._refresh_scope_badge()


def add_menu_entry(menu: QtWidgets.QMenu, win: Any) -> QtGui.QAction:
    """Add ``Smart Automations…`` to *menu* with shortcut ``Ctrl+Shift+A``."""
    act = menu.addAction("Smart Automations…")
    act.setShortcut(QtGui.QKeySequence("Ctrl+Shift+A"))
    act.triggered.connect(lambda *_: win.open_smart_automations())
    return act


# ==============================================================================
# SmartAutomationTools — MainWindow Mixin (prefix _sa_, zero method clashes)
# ==============================================================================
class SmartAutomationTools:
    """MainWindow mixin wiring the Smart Automations Hub & 1-click actions."""

    def open_smart_automations(self, initial_search: str = "") -> SmartAutomationDialog:
        """Open the Smart Automations Hub dialog."""
        dlg = SmartAutomationDialog(self, parent=self, initial_search=initial_search)
        dlg.finished.connect(dlg.deleteLater)  # else each one opened stays a hidden child of the window
        if not getattr(self, "synchronous", False):
            dlg.exec()
        return dlg

    def _sa_run_automation(self, key: str, params: dict[str, Any] | None = None) -> sa.AutomationResult:
        """Run an offline Smart Automation against ``self.project`` and refresh the UI cleanly."""
        bids, mids = ([], [])
        if hasattr(self, "_selection"):
            try:
                b, m = self._selection()
                bids, mids = list(b), list(m)
            except Exception:
                pass

        res = sa.run_automation(key, self.project, selected_bids=bids, selected_mids=mids, **(params or {}))

        if res.changed:
            if res.needs_render:
                for method in ("render_model", "render_outlines", "render_plan"):
                    fn = getattr(self, method, None)
                    if callable(fn):
                        try:
                            fn()
                        except Exception:
                            pass
            for method in ("_refresh_scenes", "_refresh_wall_bar", "_update_edit_actions"):
                fn = getattr(self, method, None)
                if callable(fn):
                    try:
                        fn()
                    except Exception:
                        pass
            plotter = getattr(self, "plotter", None)
            if plotter is not None and hasattr(plotter, "render"):
                try:
                    plotter.render()
                except Exception:
                    pass

        if hasattr(self, "_hint"):
            try:
                self._hint(f"Smart Automation · {res.summary}")
            except Exception:
                pass

        # Handle optional UI follow-ups cleanly
        if res.open_dialog == "bom":
            try:
                from . import bom_dialog
                bom_dialog.FramingBomDialog(self.project, parent=self).exec()
            except Exception:
                pass
        elif res.open_dialog == "plan_3d":
            if hasattr(self, "choose_layout"):
                try:
                    self.choose_layout(2)  # Plan + 3D side-by-side
                except Exception:
                    pass
            if hasattr(self, "zoom_extents"):
                try:
                    self.zoom_extents()
                except Exception:
                    pass
        elif res.open_dialog == "present_golden":
            if hasattr(self, "enter_present") and not getattr(self, "is_presenting", False):
                self.enter_present()
            ov = getattr(self, "present_overlay", None)
            if ov is not None and hasattr(ov, "bar") and "Sunset" in getattr(ov.bar, "time_presets", {}):
                ov.bar.time_presets["Sunset"].click()
            elif hasattr(self, "_present_sun"):
                self._present_sun(18 * 4)
            if hasattr(self, "_sc_tour_step") and getattr(self.project, "buildings", ()):
                self._sc_tour_step(1)

        return res
